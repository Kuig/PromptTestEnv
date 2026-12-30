"""Streamlit project editor — `prompttestenv editor`.

Creates and modifies benchmark projects. It never runs one: `prompttestenv gui`
does that.

Two things govern the implementation and are easy to break by accident:

**Byte fidelity.** The config files are written by hand and versioned, so opening
a project and saving it unchanged must not alter a single byte. All of that lives
in `projectio`; this module only feeds it edited values.

**Harvest-then-render.** Streamlit garbage-collects the state of widgets that a
run did not render, so reading widget keys at save time breaks the moment a
filter hides a row. Instead the model in `st.session_state.ed` is the single
source of truth: `_harvest()` copies last run's widget values into it *before*
any widget is created, and every widget then renders from the model.
"""
from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

# No sys.path manipulation: streamlit run executes this file by path, but the
# package is installed, so importing prompttestenv works without help. Inserting
# the repo root here published the package's own generic module names to every
# import that followed.

import streamlit as st

import prompttestenv.logger as logger
# The module, not its functions: the suite patches catalog.list_catalog, and
# this script re-reads the attribute on every run.
from prompttestenv import catalog
from prompttestenv import projectio as pio
from prompttestenv.api import configure_ai_logging
from prompttestenv.config import get_app_config
from prompttestenv.frontier import FRONTS, X_AXES
from prompttestenv.gui.common import browse_button
from prompttestenv.models import (
    CANDIDATE_ROLE_CANDIDATE,
    DEFAULT_GROUP,
    REASONING_SCOPES,
    Candidate,
    FinalVerdictJudgeSettings,
    ReasoningJudgeSettings,
    SimilarityJudgeSettings,
    TestCase,
    TestJudgeSettings,
    VerdictJudgeSettings,
)

logger.set_backend("streamlit")
configure_ai_logging()

st.set_page_config(page_title="PromptTestEnv Editor", page_icon="📝", layout="wide")
st.title("📝 PromptTestEnv — Project Editor")

JUDGE_TYPES = ("llm-judge", "similarity", "assert")
GLOBAL_MODES = ("llm-judge", "similarity", "assert", "none")
DIMENSION_MODES = ("split", "joint")

_NULLABLE_SENTINEL = "(config.json default)"
# Session-state key of the {widget key: first value} map _nullable_number keeps.
_NULLABLE_SEEDS_KEY = "nullable_seeds"
_NO_PROMPT = "(none)"

# Provider and model listings are live requests (an Ollama listing is one
# request per installed model), so they are fetched once per session and kept
# this long, or until the sidebar's Refresh. Session state rather than
# st.cache_data: a listing is not project state, so Load and Discard keep it,
# and nothing leaks from one session (or one test) into the next.
_CATALOG_TTL_SECONDS = 600
_CATALOG_KEY = "catalog"
_NO_MODEL_LABEL = "(none)"


# ── Model ─────────────────────────────────────────────────────────────────────

def _rows(items: list[dict]) -> list[dict]:
    """Wrap raw dicts as uid-tagged rows.

    The uid lives OUTSIDE the data dict on purpose. Carrying it inside as a
    private key and stripping it on save is one forgotten strip away from
    writing it into candidates.json.
    """
    return [{"uid": uuid4().hex, "data": item} for item in items]


def _load(project_dir: str) -> None:
    """Load a project into session state, invalidating every widget key."""
    draft = pio.load_project(project_dir)
    previous = st.session_state.get("ed", {}).get("gen", 0)
    cluster_list = draft.clusters.get("clusters", [])
    st.session_state.ed = {
        "project_dir": project_dir,
        # Bumping this changes every widget key, so every widget is created
        # fresh and seeds from the model. Without it, session state would win
        # over `value=` and the form would keep showing the previous project.
        "gen": previous + 1,
        "draft": draft,
        "candidates": _rows(draft.candidates),
        "tests": _rows(draft.tests),
        # None when the file's `clusters` is not a list of objects: that is
        # validate()'s error to report, and the rows are not rendered, so the
        # hand-written value is never overwritten from the form.
        "clusters": (
            _rows(cluster_list)
            if isinstance(cluster_list, list) and all(isinstance(c, dict) for c in cluster_list)
            else None
        ),
        # group_clusters.json keys present on disk. A key the form added and
        # then emptied again is dropped, so trying an option out and taking it
        # back leaves the file (or its absence) exactly as it was.
        "clusters_disk_keys": set(draft.clusters),
        "flash": None,
    }


def _ed() -> dict | None:
    return st.session_state.get("ed")


def _skey(name: str) -> str:
    """Scope a widget key to the current load, so Load and Discard reseed it.

    Every widget holding project state goes through here. A fixed key survives
    a Load: Streamlit keeps its state across the rerun, the harvest reads it
    back, and the previous project's value lands in the new draft.
    """
    return f"ed{st.session_state.ed['gen']}:{name}"


def _wkey(kind: str, uid: str, field: str) -> str:
    return _skey(f"{kind}:{uid}:{field}")


def _sync_draft() -> None:
    """Point the draft's lists at the current row data, in current order."""
    ed = st.session_state.ed
    ed["draft"].candidates = [row["data"] for row in ed["candidates"]]
    ed["draft"].tests = [row["data"] for row in ed["tests"]]
    if ed["clusters"] is not None:
        ed["draft"].clusters["clusters"] = [row["data"] for row in ed["clusters"]]
    _drop_added_empty_cluster_keys()


# A group_clusters.json key holding this value says nothing the absence of the
# key would not, so one the form added is removed again once it is back here.
_CLUSTER_EMPTY_VALUES = {
    "defaults": {},
    "include_in_verdict": True,
    "include_score_tables": True,
    "exclude_candidates": [],
    "clusters": [],
}


def _drop_added_empty_cluster_keys() -> None:
    ed = st.session_state.ed
    doc = ed["draft"].clusters
    for key, empty in _CLUSTER_EMPTY_VALUES.items():
        if key in doc and key not in ed["clusters_disk_keys"] and doc[key] == empty:
            del doc[key]


def _unique_label(base: str, taken: set) -> str:
    """`base` with a ' (copy)' suffix, bumped until it is not already in `taken`.

    Keeps the editor savable straight after a duplicate: `projectio.validate`
    treats a repeated candidate name or test id as a blocking error.
    """
    label = f"{base} (copy)"
    n = 2
    while label in taken:
        label = f"{base} (copy {n})"
        n += 1
    return label


def _row_action_bar(rows: list, index: int, key_prefix: str, label_field: str) -> None:
    """Move up/down, duplicate, or delete one row of `rows` in place.

    Shared by the Candidates and Test cases tabs: identical apart from which
    list they act on, the widget-key prefix, and which field of the row's
    data needs to stay unique after a duplicate (name vs id). A row's own
    uid, not its index, still identifies the widgets that live above this
    bar, so reordering here cannot shift another row's values out from
    under it.

    Args:
        rows: ed["candidates"] or ed["tests"], mutated in place.
        index: This row's position in `rows`.
        key_prefix: Short prefix ("c" or "t") making the four widget keys
            unique across both tabs.
        label_field: The row-data field _unique_label is applied to on
            duplicate ("name" or "id").
    """
    row = rows[index]
    up, down, dup, delete, _ = st.columns([1, 1, 1, 1, 6])
    if up.button("▲", key=f"{key_prefix}up:{row['uid']}", disabled=index == 0):
        rows[index - 1], rows[index] = rows[index], rows[index - 1]
        _sync_draft()
        st.rerun()
    if down.button("▼", key=f"{key_prefix}dn:{row['uid']}", disabled=index == len(rows) - 1):
        rows[index + 1], rows[index] = rows[index], rows[index + 1]
        _sync_draft()
        st.rerun()
    if dup.button("📋", key=f"{key_prefix}dup:{row['uid']}", help="Duplica"):
        clone = deepcopy(row["data"])
        if clone.get(label_field):
            clone[label_field] = _unique_label(
                clone[label_field],
                {r["data"].get(label_field) for r in rows},
            )
        rows.insert(index + 1, {"uid": uuid4().hex, "data": clone})
        _sync_draft()
        st.rerun()
    if delete.button("🗑", key=f"{key_prefix}rm:{row['uid']}"):
        rows.pop(index)
        _sync_draft()
        st.rerun()


# Field name -> how to read the widget value back. `None` means "as is".
_CANDIDATE_FIELDS = ("name", "provider", "model",
                     "disable_safety", "thinking", "system_prompt_file", "role")
_TEST_FIELDS = ("id", "group", "judge_type", "json_output", "prompt", "criteria", "file")

# judge_config.json widgets: widget key (before _skey) -> field name. Top-level scalars
# first, then one map per nested block. Harvesting from a table rather than
# assigning during render is what lets validation see an edit on the SAME run
# the user made it, instead of one run later.
_JUDGE_TOP_KEYS = {
    "jc:repetitions": "repetitions",
    "jc:rep_delay": "repetition_delay_seconds",
    "jc:timeout": "max_response_timeout_seconds",
    "jc:eval_delay": "evaluation_delay_seconds",
    "jc:media": "pass_media_to_judge",
    "jc:groups": "group_verdicts",
    "jc:verdict": "write_verdict",
    "jc:scope": "reasoning_analysis",
}

_JUDGE_BLOCK_KEYS = {
    "test_judge": {
        "tj:provider": "provider", "tj:model": "model",
        "tj:thinking": "thinking",
        "tj:safety": "disable_safety",
        "tj:sys": "evaluation_system_prompt", "tj:template": "evaluation_template",
    },
    "similarity_judge": {"sj:provider": "provider", "sj:model": "model"},
    "verdict_judge": {
        "vj:provider": "provider", "vj:model": "model",
        "vj:thinking": "thinking",
        "vj:safety": "disable_safety",
        "vj:sys": "verdict_system_prompt", "vj:template": "verdict_template",
        "vj:global": "global_verdict_template",
    },
    "reasoning_judge": {
        "rj:provider": "provider", "rj:model": "model",
        "rj:thinking": "thinking",
    },
    "global_verdict_judge": {
        "gvj:provider": "provider", "gvj:model": "model",
        "gvj:thinking": "thinking",
        "gvj:safety": "disable_safety",
    },
}

# Fields where None is a real, distinct setting that no number input can
# express, hence a checkbox+input pair (see _nullable_number): (widget key
# before _skey or _wkey, field name, cast). An unset temperature sends none, so
# the model's own default applies; the reasoning_judge knobs fall back to
# config.json.
_TEMPERATURE = ("temperature", float)
_CANDIDATE_NULLABLES = (_TEMPERATURE,)
_JUDGE_NULLABLES = {
    "test_judge": (("tj:temperature", *_TEMPERATURE),),
    "verdict_judge": (("vj:temperature", *_TEMPERATURE),),
    "global_verdict_judge": (("gvj:temperature", *_TEMPERATURE),),
    "reasoning_judge": (
        ("rj:temperature", *_TEMPERATURE),
        ("rj:ctx", "context_size", int),
        ("rj:k", "reliability_k", int),
        ("rj:units", "max_units_per_call", int),
    ),
}

_GLOBAL_KEYS = {
    "gc:mode": "mode",
    "gc:llm_judge_criteria": "llm_judge_criteria",
    "gc:similarity_criteria": "similarity_criteria",
    "gc:assert_criteria": "assert_criteria",
    "gc:other:llm_judge_criteria": "llm_judge_criteria",
    "gc:other:similarity_criteria": "similarity_criteria",
    "gc:other:assert_criteria": "assert_criteria",
}


def _widget_values(key_map: dict[str, str], nullables=()) -> dict:
    """Last run's widget values, keyed by field name.

    Args:
        key_map: Full widget key -> field name, for plain widgets.
        nullables: (full widget key, field name, cast) for checkbox+input pairs.
            Unchecked reads as None, which merge_preserving_shape writes only
            when the key was already in the file: adding an explicit null where
            the author simply omitted the key would be a change they did not make.

    Returns:
        Field name -> value, for the widgets that have state. A widget that was
        not rendered leaves its field out, so the model keeps its own value.
    """
    state = st.session_state
    values = {field: state[key] for key, field in key_map.items() if key in state}
    seeds = state.get(_NULLABLE_SEEDS_KEY, {})
    for key, field, cast in nullables:
        if f"{key}:on" not in state:
            continue
        if not state[f"{key}:on"]:
            values[field] = None
        elif key in state:
            values[field] = cast(state[key])
        elif key in seeds:
            # The box was ticked on the previous run, so its input has never
            # been rendered and holds no state yet. Its first value is the seed
            # it will show; reading it here is what lets this same run see the
            # change (and enable Save) instead of one interaction later.
            values[field] = cast(seeds[key])
    return values


def _harvest_row(kind: str, row: dict, names: tuple[str, ...], cls: type,
                 nullables=()) -> None:
    def key(name: str) -> str:
        return _wkey(kind, row["uid"], name)
    values = _widget_values({key(name): name for name in names},
                            [(key(name), name, cast) for name, cast in nullables])
    if values:
        row["data"] = pio.merge_preserving_shape(row["data"], values, cls)


def _harvest_mapping(target: dict, key_map: dict[str, str], cls: type,
                     nullables=()) -> dict:
    values = _widget_values({_skey(key): field for key, field in key_map.items()},
                            [(_skey(key), field, cast) for key, field, cast in nullables])
    return pio.merge_preserving_shape(target, values, cls) if values else target


def _mirror_pickers() -> None:
    """Turn the two picker widgets' values into their fields' on-disk form.

    The system-prompt and attachment menus hold a display value ("(none)", a
    list), not the field's value, so each row's field key is filled from its
    picker here, at harvest time. It used to be written during render, which
    is AFTER the harvest: the draft only caught up one run later, so a pick
    left Save disabled until the next interaction. That went unnoticed only
    because an unrelated spurious change had kept Save enabled.
    """
    state = st.session_state
    ed = state.ed
    for row in ed["candidates"]:
        key = _wkey("cand", row["uid"], "system_prompt_file")
        if f"{key}:pick" in state:
            picked = state[f"{key}:pick"]
            state[key] = None if picked == _NO_PROMPT else picked
    for row in ed["tests"]:
        key = _wkey("test", row["uid"], "file")
        if f"{key}:pick" in state:
            state[key] = pio.attachment_value(list(state[f"{key}:pick"]))


def _block(name: str) -> dict:
    """Read one judge block. Never creates it — see _harvest's block rule."""
    existing = st.session_state.ed["draft"].judge.get(name)
    return existing if isinstance(existing, dict) else {}


def _field(block: dict, name: str, cls: type):
    """A block field's current value, falling back to its REAL default.

    Rendering a hardcoded "" for an absent key would make the harvest see a
    change the user never made, and write the block out.
    """
    return block.get(name, pio.effective_default(cls, name))


def _harvest_final_judge() -> None:
    """Create or remove the final verdict's own judge, as its checkbox says.

    A new block starts from the verdict judge's provider and model, the two it
    must have. One that is unticked is set aside, so ticking again restores it.
    """
    name, key = "global_verdict_judge", _skey("gvj:on")
    if key not in st.session_state:
        return
    ed = st.session_state.ed
    judge = ed["draft"].judge
    present = isinstance(judge.get(name), dict)
    if st.session_state[key] and not present:
        verdict_judge = _block("verdict_judge")
        judge[name] = ed.pop("final_judge", None) or {
            field: _field(verdict_judge, field, VerdictJudgeSettings)
            for field in ("provider", "model")
        }
    elif present and not st.session_state[key]:
        ed["final_judge"] = judge.pop(name)


def _harvest() -> None:
    """Copy last run's widget values into the model, before rendering anything.

    A key that is absent — because its widget was filtered out, or Streamlit
    collected it — simply leaves the model's own value alone. That is what makes
    filtering and collapsing safe.
    """
    from prompttestenv.models import GlobalCriteria, JudgeConfig

    ed = st.session_state.ed
    draft = ed["draft"]

    _mirror_pickers()
    for row in ed["candidates"]:
        _harvest_row("cand", row, _CANDIDATE_FIELDS, Candidate, _CANDIDATE_NULLABLES)
    for row in ed["tests"]:
        _harvest_row("test", row, _TEST_FIELDS, TestCase)

    draft.judge = _harvest_mapping(draft.judge, _JUDGE_TOP_KEYS, JudgeConfig)
    _harvest_final_judge()
    for block_name, key_map in _JUDGE_BLOCK_KEYS.items():
        existing = draft.judge.get(block_name)
        if not isinstance(existing, dict) and existing is not None:
            continue
        if existing is None and block_name in pio.OPTIONAL_JUDGE_BLOCKS:
            continue
        merged = _harvest_mapping(existing or {}, key_map, pio.JUDGE_BLOCKS[block_name],
                                  _JUDGE_NULLABLES.get(block_name, ()))
        # A block the file never had is only created once it holds something
        # other than defaults. Otherwise merely opening the tab would add an
        # empty block to the file.
        if existing is not None or merged:
            draft.judge[block_name] = merged

    draft.criteria = _harvest_mapping(draft.criteria, _GLOBAL_KEYS, GlobalCriteria)
    _harvest_clusters()
    _sync_draft()


# group_clusters.json. No dataclass describes its on-disk shape (an option is
# absent to mean "inherit"), so it is harvested by hand rather than through
# merge_preserving_shape: the two rules that matter are that "inherit" REMOVES
# the key instead of writing a value, and that a number keeps its on-disk form.
_INHERIT = "(inherit)"
_CLUSTER_OPTION_FIELDS = ("x_axis", "front")


def _harvest_options(target: dict, prefix: str) -> None:
    """Read the x_axis/front/threshold widgets under `prefix` into `target`."""
    state = st.session_state
    for field in _CLUSTER_OPTION_FIELDS:
        key = f"{prefix}:{field}"
        if key not in state:
            continue
        if state[key] == _INHERIT:
            target.pop(field, None)
        else:
            target[field] = state[key]
    key = f"{prefix}:threshold"
    if f"{key}:on" in state:
        if not state[f"{key}:on"]:
            target.pop("threshold", None)
        elif key in state:
            target["threshold"] = pio.preserve_form(target.get("threshold"), state[key])


def _harvest_clusters() -> None:
    ed = st.session_state.ed
    doc = ed["draft"].clusters
    state = st.session_state

    defaults = doc.get("defaults")
    if defaults is None or isinstance(defaults, dict):
        merged = dict(defaults or {})
        _harvest_options(merged, _skey("gcl:defaults"))
        doc["defaults"] = merged

    key = _skey("gcl:include")
    if key in state:
        doc["include_in_verdict"] = bool(state[key])
    key = _skey("gcl:tables")
    if key in state:
        doc["include_score_tables"] = bool(state[key])
    key = _skey("gcl:exclude")
    if key in state:
        doc["exclude_candidates"] = list(state[key])

    for row in ed["clusters"] or []:
        data = row["data"]
        name_key = _wkey("cl", row["uid"], "name")
        if name_key in state:
            data["name"] = state[name_key]
        groups_key = _wkey("cl", row["uid"], "groups")
        if groups_key in state:
            data["groups"] = list(state[groups_key])
        _harvest_options(data, _wkey("cl", row["uid"], "opt"))


# ── Widget helpers ────────────────────────────────────────────────────────────

def _open_choice(label: str, options, current, key: str, help_text: str | None = None,
                 format_func=str):
    """A selectbox that offers `options` but keeps an out-of-vocabulary value.

    `format_func` only changes what is displayed: the value stays the raw
    option. It must return an unlisted value unchanged, since Streamlit sends a
    typed-in value back as its formatted string.
    """
    choices = list(dict.fromkeys([*options, current] if current else list(options)))
    index = choices.index(current) if current in choices else 0
    return st.selectbox(label, choices, index=index, key=key, help=help_text,
                        accept_new_options=True, format_func=format_func)


def _catalog_cache() -> dict:
    """This session's listings, emptied once they are older than the TTL."""
    cache = st.session_state.get(_CATALOG_KEY)
    if cache is None or time.monotonic() - cache["at"] > _CATALOG_TTL_SECONDS:
        cache = {"at": time.monotonic(), "providers": None, "models": {}}
        st.session_state[_CATALOG_KEY] = cache
    return cache


def _usable_providers() -> dict[str, dict] | None:
    """Provider name -> its listing entry, or None when the listing failed."""
    cache = _catalog_cache()
    if cache["providers"] is None:
        cache["providers"] = catalog.list_catalog()
    listing = cache["providers"]
    return None if listing["error"] else {p["name"]: p for p in listing["providers"]}


def _models_of(provider) -> dict:
    """One provider's model listing (a list_catalog result), fetched at most once.

    A provider the provider listing left out is not asked at all: it has no
    key or its server is down, so the request could only fail, slowly.
    """
    name = str(provider or "").strip().lower()
    cache = _catalog_cache()
    if name not in cache["models"]:
        usable = _usable_providers()
        if usable is not None and name not in usable:
            cache["models"][name] = {
                "provider": name, "models": [],
                "error": f"'{name}' is not available right now "
                         f"(no API key, or its server is not running).",
            }
        else:
            cache["models"][name] = catalog.list_catalog(name)
    return cache["models"][name]


def _provider_choice(current, key: str) -> None:
    """Provider menu: the known names plus any live one, unavailable ones marked."""
    usable = _usable_providers()
    options = [*pio.PROVIDERS, *(usable or {})]

    def label(name):
        return f"{name} (not available)" if usable is not None and name not in usable else name

    _open_choice("Provider", options, current, key, format_func=label)


def _model_label(info: dict | None, model_id: str) -> str:
    """A model's menu label: its id plus what the listing says it can do."""
    if not model_id:
        return _NO_MODEL_LABEL
    if info is None:
        return model_id
    tags = [tag for tag, on in (("reasoning", info["reasoning"]),
                                ("embeddings", info["embeddings"])) if on]
    tags += info["file_types"] or []
    if info["context_length"]:
        tags.append(f"{info['context_length'] // 1000}k ctx")
    return f"{model_id} · {', '.join(tags)}" if tags else model_id


def _model_choice(label: str, provider, current, key: str, *, embeddings: bool,
                  help_text: str | None = None) -> None:
    """Model menu from the provider's live listing, still accepting any typed id.

    The value is the raw id whatever the label says, an unlisted value is kept
    as it is, and an empty one stays empty. The listing is filtered by purpose:
    embedding models for the similarity judge, every other model elsewhere. A
    capability the listing does not know never filters a model out.
    """
    listing = _models_of(provider)
    infos = {m["id"]: m for m in listing["models"]}
    ids = [model_id for model_id, info in infos.items()
           if (info["embeddings"] is not False if embeddings
               else info["embeddings"] is not True)]
    _open_choice(label, ["", *ids], current or "", key, help_text=help_text,
                 format_func=lambda value: _model_label(infos.get(value), value))
    if listing["error"]:
        st.caption(f"No model list: {listing['error']}")


def _prefetch_catalog() -> None:
    """Fetch every listing this draft's menus will need, under one spinner."""
    names = {str(c.get("provider", "google")).strip().lower() for c in draft.candidates
             if isinstance(c, dict)}
    for block_name, cls in pio.JUDGE_BLOCKS.items():
        block = draft.judge.get(block_name)
        if not isinstance(block, dict) and block_name in pio.OPTIONAL_JUDGE_BLOCKS:
            continue
        block = block if isinstance(block, dict) else {}
        names.add(str(block.get("provider", pio.effective_default(cls, "provider"))).strip().lower())
    cache = _catalog_cache()
    missing = sorted(n for n in names if n not in cache["models"])
    if cache["providers"] is None or missing:
        with st.spinner("Asking the providers what they offer…"):
            for name in missing:
                _models_of(name)


def _online_warnings() -> list[str]:
    """catalog.online_findings over this draft, or nothing if it cannot be read."""
    try:
        candidates, judge_config, tests = draft.as_loaded()
    except Exception:
        return []  # validate() reports what is malformed
    return catalog.online_findings(candidates, judge_config, tests,
                                   _catalog_cache()["models"],
                                   verdict=judge_config.write_verdict)


def _thinking_widget(label_prefix: str, current, key: str) -> None:
    """Render `thinking` as a closed choice, or as text if the file disagrees.

    api.py normalises exactly "true"/"false"/"default" (booleans included) and
    passes anything else through verbatim, so an out-of-vocabulary value is
    shown as-is rather than silently rewritten into one of the three.

    Defined here, ahead of the Candidates tab that is this script's first
    user (the top-level `with tab_cand:` block runs at script-execution time,
    not at some later call time), rather than down by _judge_common: a
    forward reference from there is exactly why the candidates tab used to
    carry its own inline copy of this instead of calling it.
    """
    current_str = str(current).lower() if isinstance(current, bool) else current
    if current_str in pio.THINKING_CHOICES:
        st.selectbox(f"{label_prefix}Thinking", pio.THINKING_CHOICES,
                     index=pio.THINKING_CHOICES.index(current_str), key=key)
    else:
        st.text_input(f"{label_prefix}Thinking (non-standard)", value=str(current), key=key)


def _nullable_number(label: str, current, key: str, *, minimum, step, unset: str,
                     help_text: str | None = None, maximum=None, seed=None) -> None:
    """A checkbox+input pair for a field where None is a real setting.

    st.number_input cannot express None, and None here is a distinct setting
    rather than a missing one. Renders only — _harvest reads it back.

    Args:
        label: Field label, lower case.
        current: The model's value, None when unset.
        key: Full widget key; the checkbox gets ``key + ":on"``.
        minimum: Lower bound. Its type (int or float) is the input's type.
        step: Input step.
        unset: Caption shown while the box is unchecked.
        help_text: Checkbox tooltip.
        maximum: Optional upper bound.
        seed: Value the input starts from when the box is first checked;
            defaults to `minimum`.
    """
    # Recorded for _widget_values, which runs before this on the next run and
    # needs the input's first value when the box was ticked but the input has
    # not been rendered yet.
    start_if_unset = type(minimum)(minimum if seed is None else seed)
    st.session_state.setdefault(_NULLABLE_SEEDS_KEY, {})[key] = start_if_unset
    enabled = st.checkbox(
        f"Set {label}", value=current is not None, key=f"{key}:on", help=help_text,
    )
    if not enabled:
        st.caption(unset)
        return
    start = current if current is not None else start_if_unset
    st.number_input(label, min_value=minimum, max_value=maximum, step=step,
                    value=type(minimum)(start), key=key)


def _temperature_widget(current, key: str) -> None:
    """Temperature as a nullable pair: unset sends none at all."""
    _nullable_number(
        "temperature", current, key, minimum=0.0, maximum=2.0, step=0.05, seed=1.0,
        unset="Not sent: the model's own default applies.",
        help_text="Unset sends no temperature at all, so the model runs at the "
                  "sampling its provider ships it with.",
    )


def _assert_panel(criteria: str) -> None:
    """Show what test_judge.py will actually evaluate, and whether it parses."""
    st.caption("This is the expression test_judge.py will build:")
    st.code(pio.effective_lambda(criteria), language="python")
    problem = pio.check_assert_criteria(criteria)
    if problem:
        st.error(f"Cannot be parsed: {problem}")
    else:
        st.success("Parses as a lambda.")
    st.caption(
        "Must return a `(score, reasoning)` tuple. The score is NOT clamped to "
        "1-10 for assert — returning -1 deliberately means 'not measured'."
    )


# ── Sidebar ───────────────────────────────────────────────────────────────────

st.session_state.setdefault("path_input", "")

with st.sidebar:
    st.header("⚙️ Project")
    path_input = st.text_input(
        "Project directory path",
        value=st.session_state.path_input,
        placeholder="Projects/MyBenchmark",
    )
    st.session_state.path_input = path_input

    browse_button(st, "path_input")

    col_open, col_new = st.columns(2)
    if col_open.button("📂 Open", width="stretch", type="primary"):
        if not path_input:
            st.error("Project directory is required.")
        elif not Path(path_input).is_dir():
            st.error(f"'{path_input}' is not a directory.")
        else:
            _load(path_input)
            st.rerun()

    if col_new.button("✨ New", width="stretch"):
        if not path_input:
            st.error("Project directory is required.")
        else:
            try:
                created = pio.seed_project(path_input)
                _load(path_input)
                st.session_state.ed["flash"] = (
                    "success",
                    f"Created {len(created)} file(s) from the templates."
                    if created else "Directory already had every config file.",
                )
                st.rerun()
            except OSError as exc:
                st.error(f"Error: {exc}")

if _ed() is None:
    st.info("Open an existing project directory, or create one with **New**.")
    st.stop()

_harvest()

ed = st.session_state.ed
draft = ed["draft"]

# Everything the sidebar needs, computed once and shared with the headless
# editing path so the two can never disagree about what changed, what blocks a
# save, or what the next run would make of it. In the sidebar because it loads
# the draft, and anything the loaders log is rendered where they are called
# (see the fixed slots below).
with st.sidebar:
    status = pio.save_status(draft)
changed, errors, warnings = status.changed, status.errors, status.warnings


def _do_save() -> None:
    try:
        written = pio.save_project(draft)
    except OSError as exc:
        ed["flash"] = ("error", f"Could not write: {exc}")
        return
    ed["flash"] = ("success", f"Saved: {', '.join(written)}" if written else "Nothing to save.")


with st.sidebar:
    # In the sidebar on purpose: the spinner, and any warning the logger's
    # streamlit backend emits while the draft is read back, would otherwise add
    # elements above st.tabs and reset the selected tab (see the fixed slots).
    _prefetch_catalog()
    # Live-listing findings never block a save: a model missing today can be
    # pulled tomorrow, and the file is still right.
    warnings = [*warnings, *_online_warnings()]

    st.divider()
    st.caption(f"📁 `{draft.project_dir}`")

    if changed:
        st.warning("Unsaved changes: " + ", ".join(changed))
    else:
        st.success("No unsaved changes.")

    if errors:
        st.error(f"{len(errors)} error(s) block saving.")
    if warnings:
        st.info(f"{len(warnings)} warning(s).")

    # About the draft, saved or not: a change already on disk that no run has
    # dealt with yet is still there to be dealt with.
    if status.impact is not None:
        message = status.impact.describe_impact()
        if status.impact.changes:
            # Markdown folds single newlines and leading spaces away.
            st.warning(message.replace("\n  ", "\n- ").replace("\nNew:", "\n\nNew:"))
        elif message:
            st.info(message.replace("\n", "\n\n"))
        else:
            st.caption("✅ Every stored result still matches.")

    save_col, discard_col = st.columns(2)
    if save_col.button("💾 Save", width="stretch", type="primary",
                       disabled=bool(errors) or not changed):
        stale = pio.externally_modified(draft)
        if stale:
            ed["flash"] = (
                "error",
                f"Changed on disk by something else: {', '.join(stale)}. "
                "Re-open the project to pick those changes up before saving.",
            )
        else:
            _do_save()
        st.rerun()

    if discard_col.button("↩️ Discard", width="stretch", disabled=not changed):
        _load(draft.project_dir)
        st.rerun()

    if st.button("🔄 Refresh model lists", width="stretch",
                 help="Ask the providers again which models they offer. The lists "
                      f"are otherwise kept for {_CATALOG_TTL_SECONDS // 60} minutes."):
        st.session_state.pop(_CATALOG_KEY, None)
        st.rerun()

    st.caption("This editor never runs a benchmark — use `prompttestenv gui` for that.")

# ── Fixed slots above the tabs ────────────────────────────────────────────────
# Each of these two blocks holds a VARIABLE number of elements: the flash
# message comes and goes, and the validation output grows and shrinks as you
# type. Rendered directly, that changes how many elements sit before st.tabs —
# which changes the tabs' own identity in the element tree, so Streamlit
# rebuilds them and the selection snaps back to the first tab. Editing the
# evaluation template did exactly that, because its validation flips between
# error, warning and neither.
#
# An unconditional st.container() is ONE element however much (or little) goes
# inside it, so the tabs' position is constant. Do not unwrap these.

flash_slot = st.container()
issues_slot = st.container()

with flash_slot:
    flash = ed["flash"]
    if flash:
        level, text = flash
        getattr(st, level)(text)
        ed["flash"] = None

with issues_slot:
    for message in errors:
        st.error(message)
    for message in warnings:
        st.warning(message)

tab_cand, tab_tests, tab_judge, tab_global, tab_prompts, tab_files, tab_clusters = st.tabs(
    ["Candidates", "Test cases", "Judge config", "Global criteria",
     "System prompts", "Test files", "Group clusters"]
)


# ── Candidates ────────────────────────────────────────────────────────────────

with tab_cand:
    if st.button("➕ Add candidate", key="add_cand"):
        ed["candidates"].append(
            {"uid": uuid4().hex, "data": pio.blank_row(Candidate)}
        )
        _sync_draft()
        st.rerun()

    if ed["candidates"]:
        st.dataframe(
            [{"name": c["data"].get("name"), "provider": c["data"].get("provider"),
              "model": c["data"].get("model"),
              "system prompt": c["data"].get("system_prompt_file") or "—",
              "role": c["data"].get("role", "candidate")}
             for c in ed["candidates"]],
            width="stretch", hide_index=True,
        )

    prompt_names = draft.system_prompt_names()
    used_roles = [
        c["data"]["role"] for c in ed["candidates"]
        if isinstance(c["data"].get("role"), str) and c["data"]["role"].strip()
    ]

    for index, row in enumerate(ed["candidates"]):
        data = row["data"]
        title = f"{index + 1}. {data.get('name') or '(unnamed)'} — " \
                f"{data.get('provider', '')}/{data.get('model') or '?'}"
        # The uid-scoped key gives the expander a stable, label-independent
        # identity. Without it, editing name/provider/model changes `title`,
        # Streamlit sees a brand-new expander and re-applies `expanded=`, and
        # the panel snaps shut mid-edit.
        with st.expander(title, expanded=len(ed["candidates"]) <= 3,
                         key=f"cexp:{row['uid']}"):
            st.text_input("Name", value=data.get("name") or "",
                          key=_wkey("cand", row["uid"], "name"))
            left, right = st.columns(2)
            with left:
                _provider_choice(data.get("provider", "google"),
                                 _wkey("cand", row["uid"], "provider"))
            with right:
                _model_choice("Model", data.get("provider", "google"), data.get("model"),
                              _wkey("cand", row["uid"], "model"), embeddings=False)

            left, mid, right = st.columns(3)
            with left:
                _temperature_widget(data.get("temperature"),
                                    _wkey("cand", row["uid"], "temperature"))
            with mid:
                _thinking_widget("", data.get("thinking", "default"),
                                  _wkey("cand", row["uid"], "thinking"))
            with right:
                st.checkbox("Disable safety filters",
                            value=bool(data.get("disable_safety", False)),
                            key=_wkey("cand", row["uid"], "disable_safety"),
                            help="Google Gemini only.")

            prompt_col, role_col = st.columns([2, 1])
            current_prompt = data.get("system_prompt_file")
            options = [_NO_PROMPT] + prompt_names
            if current_prompt and current_prompt not in prompt_names:
                options.append(current_prompt)
            # Read back by _mirror_pickers, which turns "(none)" into None.
            prompt_col.selectbox(
                "System prompt file", options,
                index=options.index(current_prompt) if current_prompt in options else 0,
                key=f"{_wkey('cand', row['uid'], 'system_prompt_file')}:pick",
                help="A bare filename, resolved under system_prompts/.",
            )
            # Free text: the menu offers the default, "baseline" and every role
            # another candidate already uses, and accepts a new one. A value
            # that is not usable text is still shown, never rewritten, and
            # validate() reports it as an error.
            with role_col:
                _open_choice(
                    "Role", [CANDIDATE_ROLE_CANDIDATE, "baseline", *used_roles],
                    data.get("role", CANDIDATE_ROLE_CANDIDATE),
                    _wkey("cand", row["uid"], "role"),
                    help_text="Groups candidates in the report's efficiency frontiers: "
                              "each role gets a frontier and a table of its own, and its "
                              "own marker shape. Changing it outdates no stored result.",
                )

            extras = [k for k in data if k not in _CANDIDATE_FIELDS]
            if extras:
                st.caption("Preserved extra keys: " + ", ".join(extras))

            _row_action_bar(ed["candidates"], index, "c", "name")


# ── Test cases ────────────────────────────────────────────────────────────────

def _attachments_of(data: dict) -> list[str]:
    """A test case's attachments, tolerating a `file` the run would reject.

    Rendering must not crash on a hand-written file: pio.validate() is what
    reports the malformed value, as an error that blocks the save.
    """
    try:
        return pio.attachment_paths(data.get("file"))
    except ValueError:
        return []


with tab_tests:
    if st.button("➕ Add test case", key="add_test"):
        ed["tests"].append(
            {"uid": uuid4().hex, "data": pio.blank_row(TestCase)}
        )
        _sync_draft()
        st.rerun()

    all_groups = sorted({str(t["data"].get("group", "Default group")) for t in ed["tests"]})
    filter_col, group_col = st.columns([1, 2])
    needle = filter_col.text_input("Filter by id or prompt", key=_skey("test_filter"))
    chosen_groups = group_col.multiselect("Groups", all_groups, key=_skey("test_groups"))

    if ed["tests"]:
        st.dataframe(
            [{"id": t["data"].get("id"), "group": t["data"].get("group", "Default group"),
              "judge": t["data"].get("judge_type", "llm-judge"),
              "attachments": ", ".join(_attachments_of(t["data"])) or "—"}
             for t in ed["tests"]],
            width="stretch", hide_index=True,
        )

    attachments = draft.test_file_names()
    embedding_model = (draft.judge.get("similarity_judge") or {}).get("model", "bge-m3")

    for index, row in enumerate(ed["tests"]):
        data = row["data"]
        group = str(data.get("group", "Default group"))
        if chosen_groups and group not in chosen_groups:
            continue
        if needle and needle.lower() not in (
            f"{data.get('id', '')} {data.get('prompt', '')}".lower()
        ):
            continue

        judge_type = data.get("judge_type", "llm-judge")
        # uid-scoped key: same reason as the candidates expander — the header
        # interpolates id/group/judge_type, so without a stable key the panel
        # collapses the moment one of them is edited.
        with st.expander(f"{data.get('id') or '(no id)'} · [{group}] · {judge_type}",
                         key=f"texp:{row['uid']}"):
            left, right = st.columns(2)
            with left:
                st.text_input("ID", value=data.get("id") or "",
                              key=_wkey("test", row["uid"], "id"))
            with right:
                _open_choice("Group", all_groups or ["Default group"], group,
                             _wkey("test", row["uid"], "group"))

            st.radio("Judge type", JUDGE_TYPES,
                     index=JUDGE_TYPES.index(judge_type) if judge_type in JUDGE_TYPES else 0,
                     horizontal=True, key=_wkey("test", row["uid"], "judge_type"))
            st.checkbox("Ask for JSON output",
                        value=bool(data.get("json_output", False)),
                        key=_wkey("test", row["uid"], "json_output"),
                        help="Puts the candidate in the provider's JSON mode for "
                             "this test. Not available on anthropic yet.")

            st.text_area("Prompt", value=data.get("prompt") or "", height=180,
                         key=_wkey("test", row["uid"], "prompt"))

            criteria = data.get("criteria") or ""
            if judge_type == "similarity":
                label = "Reference text (embedded and compared against the response)"
                help_text = f"Embedded with {embedding_model}, scaled to 1-10."
            elif judge_type == "assert":
                label = "Assert lambda body"
                help_text = "Evaluated unsandboxed at run time. Never executed here."
            else:
                label = "Criteria (given to the judge, not to the candidate)"
                help_text = None
            st.text_area(label, value=criteria, height=160, help=help_text,
                         key=_wkey("test", row["uid"], "criteria"))
            if judge_type == "assert":
                _assert_panel(criteria)

            current_files = _attachments_of(data)
            options = [f"{pio.TEST_FILES_DIR}/{n}" for n in attachments]
            # A referenced-but-absent path stays selectable, so it remains
            # visible in the UI instead of silently dropping out of the file.
            options += [p for p in current_files if p not in options]
            # Read back by _mirror_pickers, through attachment_value.
            st.multiselect(
                "Attachments", options, default=current_files,
                help="Sent to the candidate, and to the judge when "
                     "pass_media_to_judge is on. Order is the order they reach "
                     "the model.",
                key=f"{_wkey('test', row['uid'], 'file')}:pick",
            )

            extras = [k for k in data if k not in _TEST_FIELDS]
            if extras:
                st.caption("Preserved extra keys: " + ", ".join(extras))

            _row_action_bar(ed["tests"], index, "t", "id")


# ── Judge config ──────────────────────────────────────────────────────────────

def _judge_common(block: dict, prefix: str, cls: type, *, safety: bool) -> None:
    """Render one judge block's shared fields. Renders only — see _harvest."""
    left, right = st.columns(2)
    with left:
        _provider_choice(_field(block, "provider", cls), _skey(f"{prefix}:provider"))
    with right:
        _model_choice("Model", _field(block, "provider", cls), _field(block, "model", cls),
                      _skey(f"{prefix}:model"), embeddings=False)
    left, mid, right = st.columns(3)
    with left:
        _temperature_widget(_field(block, "temperature", cls), _skey(f"{prefix}:temperature"))
    with mid:
        _thinking_widget("", _field(block, "thinking", cls), _skey(f"{prefix}:thinking"))
    if safety:
        with right:
            st.checkbox("Disable safety filters",
                        value=bool(_field(block, "disable_safety", cls)),
                        key=_skey(f"{prefix}:safety"))


with tab_judge:
    with st.expander("General", expanded=True):
        left, right = st.columns(2)
        with left:
            st.number_input("Repetitions", min_value=1, step=1,
                            value=int(draft.judge.get("repetitions", 5)),
                            key=_skey("jc:repetitions"))
            st.number_input("Delay between repetitions (s)", min_value=0.0, step=0.5,
                            value=float(draft.judge.get("repetition_delay_seconds", 2)),
                            key=_skey("jc:rep_delay"))
        with right:
            st.number_input("Response timeout (s)", min_value=1.0, step=10.0,
                            value=float(draft.judge.get("max_response_timeout_seconds", 240)),
                            key=_skey("jc:timeout"))
            st.number_input("Delay between evaluations (s)", min_value=0.0, step=0.5,
                            value=float(draft.judge.get("evaluation_delay_seconds", 2)),
                            key=_skey("jc:eval_delay"))

        st.checkbox("Pass attachments to the judge too",
                    value=bool(draft.judge.get("pass_media_to_judge", False)), key=_skey("jc:media"))
        st.checkbox("Write a verdict", value=bool(draft.judge.get("write_verdict", True)),
                    key=_skey("jc:verdict"),
                    help="Off, reports hold charts and tables only and no verdict judge is "
                         "called. One run can choose otherwise with --verdict or --no-verdict.")
        st.checkbox("One verdict per group (plus a global one)",
                    value=bool(draft.judge.get("group_verdicts", False)), key=_skey("jc:groups"))

        scope = draft.judge.get("reasoning_analysis", "none")
        scope = scope if scope in REASONING_SCOPES else "none"
        st.radio(
            "Reasoning analysis scope", REASONING_SCOPES,
            index=REASONING_SCOPES.index(scope), horizontal=True, key=_skey("jc:scope"),
            help="'best' and 'worst' analyse only the highest- or the lowest-scoring "
                 "repetition of each candidate x test, costing `repetitions` times less "
                 "than 'all'. 'best+worst' analyses both and reports two profiles.",
        )
        st.caption(
            "🔓 Changing this never outdates a stored response or score."
        )

    with st.expander("Test judge"):
        block = _block("test_judge")
        _judge_common(block, "tj", TestJudgeSettings, safety=True)
        st.text_area("System prompt", value=_field(block, "evaluation_system_prompt", TestJudgeSettings),
                     height=200, key=_skey("tj:sys"))
        template = _field(block, "evaluation_template", TestJudgeSettings)
        st.text_area("Evaluation template", value=template, height=280, key=_skey("tj:template"))

        st.caption("This is the only template still passed through `str.format()`:")
        for placeholder in pio.EVALUATION_PLACEHOLDERS:
            token = "{" + placeholder + "}"
            st.caption(("✅ " if token in template else "⚠️ ") + token)
        error, warning = pio.check_evaluation_template(template)
        if error:
            st.error(f"Template {error}")
        elif warning:
            st.warning(f"Template {warning}")
        else:
            st.success("Template formats correctly.")

    with st.expander("Similarity judge"):
        block = _block("similarity_judge")
        left, right = st.columns(2)
        with left:
            _provider_choice(_field(block, "provider", SimilarityJudgeSettings),
                             _skey("sj:provider"))
        with right:
            _model_choice("Embedding model", _field(block, "provider", SimilarityJudgeSettings),
                          _field(block, "model", SimilarityJudgeSettings), _skey("sj:model"),
                          embeddings=True, help_text="An embedding model, not a chat model.")
        st.caption(
            "This block has exactly two keys. Anything else is dropped at load "
            "(`models._settings_from_dict`), though the editor still preserves it on disk."
        )

    with st.expander("Verdict judge"):
        block = _block("verdict_judge")
        if not draft.judge.get("write_verdict", True):
            st.info("\"Write a verdict\" is off, so this judge is not called.")
        _judge_common(block, "vj", VerdictJudgeSettings, safety=True)
        st.text_area("System prompt", value=_field(block, "verdict_system_prompt", VerdictJudgeSettings),
                     height=200, key=_skey("vj:sys"))
        st.text_area("Verdict template", value=_field(block, "verdict_template", VerdictJudgeSettings),
                     height=300, key=_skey("vj:template"))
        if not draft.judge.get("group_verdicts"):
            st.info("Group verdicts are off, so everything below is unused.")
        st.text_area("Global verdict template",
                     value=_field(block, "global_verdict_template", VerdictJudgeSettings),
                     height=300, key=_skey("vj:global"))
        st.caption(
            "Both templates are appended verbatim after the data — braces are "
            "literal and there are no `{placeholders}` to fill in."
        )
        has_final_judge = isinstance(draft.judge.get("global_verdict_judge"), dict)
        st.checkbox("Use a different model for the final verdict", value=has_final_judge,
                    key=_skey("gvj:on"),
                    help="The prompts stay the ones above. The settings below apply whole: "
                         "nothing is inherited from the verdict judge.")
        if has_final_judge:
            _judge_common(_block("global_verdict_judge"), "gvj", FinalVerdictJudgeSettings,
                          safety=True)

    with st.expander("Reasoning judge"):
        st.info(
            "🔓 Editing this block, or the scope above, never outdates a stored "
            "response or score."
        )
        block = _block("reasoning_judge")
        _judge_common(block, "rj", ReasoningJudgeSettings, safety=False)  # this block has no disable_safety

        defaults = get_app_config().reasoning_defaults
        left, right = st.columns(2)
        with left:
            current_mode = block.get("dimension_mode")
            options = [_NULLABLE_SENTINEL, *DIMENSION_MODES]
            picked = st.selectbox(
                "Dimension mode", options,
                index=options.index(current_mode) if current_mode in options else 0,
                key=_skey("rj:dimmode"),
                help="'split' asks one question per dimension, 'joint' asks all three "
                     "in one call, which is cheaper and enough for a strong remote "
                     "judge. Use the same mode in every project you compare.",
            )
            if "dimension_mode" in block or picked != _NULLABLE_SENTINEL:
                block["dimension_mode"] = None if picked == _NULLABLE_SENTINEL else picked

            _nullable_number(
                "context size", block.get("context_size"), _skey("rj:ctx"),
                minimum=256, step=1024, unset="Using the server's own default.",
                help_text="Ollama only. Unset (or 0) means the server default.",
            )
        with right:
            _nullable_number(
                "reliability k", block.get("reliability_k"), _skey("rj:k"),
                minimum=1, step=1,
                unset=f"Using the config.json default: {defaults.reliability_k}",
                help_text="How many times each scoring call is repeated.",
            )
            _nullable_number(
                "max units per call", block.get("max_units_per_call"), _skey("rj:units"),
                minimum=1, step=10,
                unset=f"Using the config.json default: {defaults.max_units_per_call}",
                help_text="Trace units sent to the judge in one request.",
            )


# ── Global criteria ───────────────────────────────────────────────────────────

_CRITERIA_FIELDS = {
    "llm-judge": ("llm_judge_criteria", "Rubric handed to the judge"),
    "similarity": ("similarity_criteria", "Reference text to embed against"),
    "assert": ("assert_criteria", "Assert lambda body"),
}

with tab_global:
    mode = draft.criteria.get("mode", "llm-judge")
    active = mode if mode in GLOBAL_MODES else "llm-judge"
    st.radio(
        "Mode", GLOBAL_MODES, index=GLOBAL_MODES.index(active), horizontal=True, key=_skey("gc:mode"),
        help="Scored on every response, independently of the per-test criteria.",
    )

    if active == "none":
        st.info("Global scoring is disabled. The criteria below are kept in the file.")
    else:
        field_name, label = _CRITERIA_FIELDS[active]
        criteria_text = draft.criteria.get(field_name, "")
        st.text_area(label, value=criteria_text, height=200, key=_skey(f"gc:{field_name}"))
        if active == "assert":
            _assert_panel(criteria_text)

    # All three are rendered whatever the mode: the schema is flat and every
    # field is always present on disk, so hiding the inactive ones would only
    # invite deleting them by accident.
    with st.expander("Criteria for the other modes (kept in the file)"):
        for other, (field_name, label) in _CRITERIA_FIELDS.items():
            if other == active:
                continue
            st.text_area(f"{label} — {other}", value=draft.criteria.get(field_name, ""),
                         height=140, key=_skey(f"gc:other:{field_name}"))


# ── System prompts and test files ─────────────────────────────────────────────

# The write/delete rules, the ".txt" constraint and the "still used by" guard all
# live in projectio, so the headless editing path enforces exactly the same ones.
# What stays here is only the widgets and the wording.
_NOT_TRACKED_WARNING = f"⚠️ **{pio.ASSETS_NOT_TRACKED}**"


def _asset_users(kind: str, name: str) -> list[str]:
    """asset_users() against the rows being edited, not the last-synced draft."""
    _sync_draft()
    return [u for u in pio.asset_users(draft, kind, name) if u]


with tab_prompts:
    st.warning(_NOT_TRACKED_WARNING)
    names = draft.system_prompt_names()
    choice = st.selectbox("File", ["➕ New file…", *names], key=_skey("sp:pick"))

    if choice == "➕ New file…":
        new_name = st.text_input("Filename", value="", placeholder="my_prompt.txt",
                                 key=_skey("sp:newname"))
        content = st.text_area("Content", value="", height=400, key=_skey("sp:newbody"))
        if st.button("Create", key="sp:create"):
            try:
                pio.write_asset(draft, pio.SYSTEM_PROMPTS_DIR, new_name, content)
                st.rerun()
            except (ValueError, OSError) as exc:
                st.error(str(exc))
    else:
        path = draft.system_prompts_dir / choice
        body = st.text_area("Content", value=path.read_text(encoding="utf-8"),
                            height=400, key=_skey(f"sp:body:{choice}"))
        users = _asset_users(pio.SYSTEM_PROMPTS_DIR, choice)
        st.caption("Used by: " + (", ".join(users) if users else "nothing"))

        save_col, delete_col = st.columns(2)
        if save_col.button("💾 Save prompt", key="sp:save"):
            try:
                pio.write_asset(draft, pio.SYSTEM_PROMPTS_DIR, choice, body)
                st.success(f"Saved {choice}")
            except (ValueError, OSError) as exc:
                st.error(str(exc))
        if delete_col.button("🗑 Delete", key="sp:delete"):
            try:
                pio.delete_asset(draft, pio.SYSTEM_PROMPTS_DIR, choice)
                st.rerun()
            except (ValueError, OSError) as exc:
                st.error(str(exc))

with tab_files:
    st.warning(_NOT_TRACKED_WARNING)
    uploaded = st.file_uploader("Add attachments", accept_multiple_files=True, key=_skey("tf:upload"))
    if uploaded:
        for item in uploaded:
            safe = Path(item.name).name
            try:
                pio.write_asset(draft, pio.TEST_FILES_DIR, safe, item.getvalue())
                st.success(f"Stored {safe}")
            except (ValueError, OSError) as exc:
                st.error(f"{item.name}: {exc}")

    for name in draft.test_file_names():
        path = draft.test_files_dir / name
        users = _asset_users(pio.TEST_FILES_DIR, name)
        left, right = st.columns([5, 1])
        left.write(
            f"**{name}** — {path.stat().st_size:,} bytes · used by: "
            + (", ".join(users) if users else "nothing")
        )
        if right.button("🗑", key=f"tf:rm:{name}"):
            try:
                pio.delete_asset(draft, pio.TEST_FILES_DIR, name)
                st.rerun()
            except (ValueError, OSError) as exc:
                st.error(str(exc))


# ── Group clusters ────────────────────────────────────────────────────────────

def _choice_with_inherit(label: str, options, current, key: str, inherit_label: str) -> None:
    """A closed choice whose first entry means "not set here", keeping an odd value."""
    choices = [_INHERIT, *options]
    if current is not None and current not in choices:
        choices.append(current)
    st.selectbox(
        label, choices, index=choices.index(current) if current is not None else 0, key=key,
        format_func=lambda v: inherit_label if v == _INHERIT else str(v),
    )


def _cluster_option_widgets(current: dict, prefix: str, *, defaults: bool) -> None:
    """The x_axis / front / threshold trio, for `defaults` or for one cluster.

    Renders only; _harvest_options reads it back. A threshold the file holds as
    something other than a number is shown, not offered, so the form never
    rewrites it: validate() reports it as an error to fix by hand.
    """
    inherit = "(not set: {})" if defaults else "(inherit: {})"
    x_col, front_col, threshold_col = st.columns(3)
    with x_col:
        _choice_with_inherit("Cost axis (x)", X_AXES, current.get("x_axis"), f"{prefix}:x_axis",
                             inherit.format("time" if defaults else "defaults"))
    with front_col:
        _choice_with_inherit("Frontier", FRONTS, current.get("front"), f"{prefix}:front",
                             inherit.format("upper" if defaults else "defaults"))
    with threshold_col:
        threshold = current.get("threshold")
        if threshold is not None and (
            isinstance(threshold, bool) or not isinstance(threshold, (int, float))
        ):
            st.caption(f"Threshold `{threshold!r}` is not a number: fix it by hand.")
        else:
            _nullable_number(
                "threshold", threshold, f"{prefix}:threshold",
                minimum=0.0, maximum=10.0, step=0.5, seed=6.0,
                unset="Every frontier candidate is listed." if defaults
                      else "Inherited from the defaults.",
                help_text="Filters only the listed frontier (the table and the verdict "
                          "payload): above it on an upper frontier, below it on a lower "
                          "one. The plot always shows the whole frontier.",
            )


with tab_clusters:
    st.info(
        "Optional. Configures the report's efficiency frontiers (mean cost against "
        "mean task score) and groups test groups into clusters, each with its own "
        "panel. Editing it never outdates a stored result, and "
        "`prompttestenv render` picks it up at no cost."
    )
    clusters_doc = draft.clusters
    test_groups = list(dict.fromkeys(
        str(t["data"].get("group") or DEFAULT_GROUP) for t in ed["tests"]
    ))
    candidate_names = [str(c["data"]["name"]) for c in ed["candidates"] if c["data"].get("name")]

    st.subheader("Defaults")
    st.caption("Used by every per-group panel and by 'All tests', and inherited by "
               "each cluster that does not set its own.")
    cl_defaults = clusters_doc.get("defaults")
    if cl_defaults is None or isinstance(cl_defaults, dict):
        _cluster_option_widgets(cl_defaults or {}, _skey("gcl:defaults"), defaults=True)
    else:
        st.caption("`defaults` in the file is not an object: fix it by hand.")

    include = clusters_doc.get("include_in_verdict", True)
    if isinstance(include, bool):
        st.checkbox("Send the frontiers to the verdict judge", value=include,
                    key=_skey("gcl:include"))
    else:
        st.caption("`include_in_verdict` in the file is not true/false: fix it by hand.")

    tables = clusters_doc.get("include_score_tables", True)
    if isinstance(tables, bool):
        st.checkbox("Show the computed score tables", value=tables, key=_skey("gcl:tables"),
                    help="The score tables beside the verdicts in the HTML report, and the overall "
                         "ranking the final verdict receives. Turn it off when the candidates are "
                         "not being compared.")
    else:
        st.caption("`include_score_tables` in the file is not true/false: fix it by hand.")

    excluded = clusters_doc.get("exclude_candidates", [])
    if isinstance(excluded, list) and all(isinstance(c, str) for c in excluded):
        st.multiselect(
            "Exclude candidates", list(dict.fromkeys([*candidate_names, *excluded])),
            default=excluded, key=_skey("gcl:exclude"),
            help="Left out of every panel entirely. To keep a candidate as a "
                 "reference point instead, give it the baseline role.",
        )
    else:
        st.caption("`exclude_candidates` in the file is not a list of names: fix it by hand.")

    st.subheader("Clusters")
    if ed["clusters"] is None:
        st.caption("`clusters` in the file is not a list of objects: fix it by hand.")
    else:
        if st.button("➕ Add cluster", key="add_cluster"):
            ed["clusters"].append({"uid": uuid4().hex, "data": {"name": "", "groups": []}})
            _sync_draft()
            st.rerun()
        for index, row in enumerate(ed["clusters"]):
            data = row["data"]
            groups = data.get("groups", [])
            groups_ok = isinstance(groups, list) and all(isinstance(g, str) for g in groups)
            title = f"{data.get('name') or '(unnamed)'} · " + (
                f"{len(groups)} group{'s' if len(groups) != 1 else ''}" if groups_ok else "?"
            )
            with st.expander(title, expanded=len(ed["clusters"]) <= 3,
                             key=f"clexp:{row['uid']}"):
                st.text_input("Name", value=str(data.get("name") or ""),
                              key=_wkey("cl", row["uid"], "name"))
                if groups_ok:
                    st.multiselect(
                        "Groups", list(dict.fromkeys([*test_groups, *groups])),
                        default=groups, key=_wkey("cl", row["uid"], "groups"),
                    )
                else:
                    st.caption("`groups` in the file is not a list of names: fix it by hand.")
                _cluster_option_widgets(data, _wkey("cl", row["uid"], "opt"), defaults=False)
                if st.button("🗑 Remove cluster", key=f"clrm:{row['uid']}"):
                    ed["clusters"].pop(index)
                    _sync_draft()
                    st.rerun()
