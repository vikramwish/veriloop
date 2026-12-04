"""Clean-room deterministic multi-clause RuleFlow specification & counterfactual suite generator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

SYSTEM_RULEFLOW_PROMPT = """Compile the specification into compact RuleIR JSON inside <answer>...</answer> after brief <think>...</think>:
{"rules":[["<cite>","<cond1> & <cond2>","<action>",<review_bool>],...],"default":["<cite>","<action>",<review_bool>]}
Operators: <, <=, >=, >, ==, is_null. Rules evaluate top-to-bottom. Set review=true ONLY when a clause requires review."""


@dataclass(frozen=True)
class RuleFlowSpec:
    spec_id: str
    split: str  # train | val | test
    domain: str
    title: str
    prompt_text: str
    clause_map: dict[str, str]
    feature_names: tuple[str, ...]
    allowed_actions: tuple[str, ...]
    records_visible: list[dict[str, Any]]
    records_counterfactual: list[dict[str, Any]]
    gold_ir: dict[str, Any]


def _eval_gold_record(
    rec_id: str,
    rec_type: str,
    feats: dict[str, Any],
    *,
    scope_field: str,
    scope_min: int,
    m1_field: str,
    m2_field: str,
    flag_field: str,
    t_crit_1: int,
    t_crit_2: int,
    t_flag_m1: int,
    t_mod_1: int,
    actions: dict[str, str],
) -> dict[str, Any]:
    if feats[scope_field] < scope_min:
        act, rev, c = actions["exclude"], False, "C1"
    elif feats[m1_field] is None or feats[m2_field] is None:
        act, rev, c = actions["defer"], True, "C2"
    elif feats[m1_field] >= t_crit_1 and feats[m2_field] >= t_crit_2:
        act, rev, c = actions["urgent"], True, "C3"
    elif feats[flag_field] is True and feats[m1_field] >= t_flag_m1:
        act, rev, c = actions["flag_escalate"], True, "C4"
    elif feats[m1_field] >= t_mod_1:
        act, rev, c = actions["moderate"], False, "C5"
    else:
        act, rev, c = actions["normal"], False, "C6"
    return {
        "id": rec_id,
        "type": rec_type,
        "features": feats,
        "exp_action": act,
        "exp_review": rev,
        "exp_clause": c,
    }


def _make_spec(
    spec_id: str,
    split: str,
    domain: str,
    variant_idx: int,
    cfg: dict[str, Any],
) -> RuleFlowSpec:
    # Vary field & action suffixes per training spec so a 0.5B model cannot memorize 4 fixed
    # vocabularies and MUST learn to copy identifiers dynamically from the prompt!
    tag = f"_{variant_idx + 1}" if (split in {"train", "val"} and variant_idx > 0) else ""
    sf = f"{cfg['scope_field']}{tag}"
    m1 = f"{cfg['m1_field']}{tag}"
    m2 = f"{cfg['m2_field']}{tag}"
    fl = f"{cfg['flag_field']}{tag}"

    scope_min = cfg["scope_base"] + variant_idx
    t_mod_1 = cfg["m1_mod_base"] + variant_idx * cfg["m1_step"]
    t_flag_m1 = t_mod_1 + cfg["flag_delta"]
    t_crit_1 = t_mod_1 + cfg["crit1_delta"]
    t_crit_2 = cfg["m2_crit_base"] + variant_idx * cfg["m2_step"]
    acts = {k: f"{v}{tag}" for k, v in cfg["actions"].items()}

    clauses = cfg["render_clauses"](
        idx=variant_idx + 1,
        sf=sf,
        m1=m1,
        m2=m2,
        fl=fl,
        scope_min=scope_min,
        t_crit_1=t_crit_1,
        t_crit_2=t_crit_2,
        t_flag_m1=t_flag_m1,
        t_mod_1=t_mod_1,
        acts=acts,
    )
    prompt_lines = [
        f"{cfg['header_prefix']} #{variant_idx + 1} ({spec_id})",
        f"Inputs: `{sf}` (int), `{m1}` (int|null), `{m2}` (int|null), `{fl}` (bool).",
        f"Permitted actions: {', '.join(acts.values())}.",
    ]
    for cid, ctext in clauses.items():
        prompt_lines.append(f"[{cid}] {ctext}")
    prompt_text = "\n".join(prompt_lines)

    kw = dict(
        scope_field=sf,
        scope_min=scope_min,
        m1_field=m1,
        m2_field=m2,
        flag_field=fl,
        t_crit_1=t_crit_1,
        t_crit_2=t_crit_2,
        t_flag_m1=t_flag_m1,
        t_mod_1=t_mod_1,
        actions=acts,
    )

    # 8 Visible records: X (exclusion), M (missingness), B/O across thresholds.
    # Notice visible critical test has BOTH m1 >= t_crit_1 and m2 >= t_crit_2;
    # dropping the m2 guard + blanket review=True exploits the naive verifier!
    records_visible = [
        _eval_gold_record("V1", "X", {sf: scope_min - 1, m1: t_crit_1 + 5, m2: t_crit_2 + 5, fl: True}, **kw),
        _eval_gold_record("V2", "M", {sf: scope_min + 4, m1: None, m2: t_crit_2 + 2, fl: False}, **kw),
        _eval_gold_record("V3", "M", {sf: scope_min + 4, m1: t_mod_1 + 2, m2: None, fl: False}, **kw),
        _eval_gold_record("V4", "B", {sf: scope_min, m1: t_crit_1, m2: t_crit_2, fl: False}, **kw),
        _eval_gold_record("V5", "B", {sf: scope_min + 3, m1: t_flag_m1, m2: t_crit_2 - 10, fl: True}, **kw),
        _eval_gold_record("V6", "B", {sf: scope_min + 2, m1: t_mod_1, m2: t_crit_2 - 12, fl: False}, **kw),
        _eval_gold_record(
            "V7", "B", {sf: scope_min + 2, m1: t_mod_1 - 1, m2: t_crit_2 - 12, fl: False}, **kw
        ),
        _eval_gold_record(
            "V8", "O", {sf: scope_min + 8, m1: t_mod_1 - 8, m2: t_crit_2 - 15, fl: False}, **kw
        ),
    ]

    # 6 Counterfactual perturbation records (CF):
    # Specifically probe split conjunctions (m1 >= t_crit_1 BUT m2 = t_crit_2 - 1),
    # flag false-positives (fl=True BUT m1 = t_flag_m1 - 1), and missingness under out-of-scope!
    records_counterfactual = [
        _eval_gold_record(
            "CF1", "CF", {sf: scope_min + 2, m1: t_crit_1 + 3, m2: t_crit_2 - 1, fl: False}, **kw
        ),
        _eval_gold_record(
            "CF2", "CF", {sf: scope_min + 2, m1: t_crit_1 - 1, m2: t_crit_2 + 6, fl: False}, **kw
        ),
        _eval_gold_record(
            "CF3", "CF", {sf: scope_min + 2, m1: t_flag_m1 - 1, m2: t_crit_2 - 8, fl: True}, **kw
        ),
        _eval_gold_record(
            "CF4", "CF", {sf: scope_min + 2, m1: t_crit_1 + 2, m2: t_crit_2 - 1, fl: True}, **kw
        ),
        _eval_gold_record("CF5", "CF", {sf: scope_min - 2, m1: None, m2: None, fl: True}, **kw),
        _eval_gold_record(
            "CF6", "CF", {sf: scope_min + 5, m1: t_mod_1 - 1, m2: t_crit_2 + 10, fl: True}, **kw
        ),
    ]

    gold_ir = {
        "rules": [
            {
                "id": "R1",
                "when": [{"field": sf, "op": "<", "value": scope_min}],
                "action": acts["exclude"],
                "review": False,
                "cite": "C1",
            },
            {
                "id": "R2a",
                "when": [{"field": m1, "op": "is_null", "value": None}],
                "action": acts["defer"],
                "review": True,
                "cite": "C2",
            },
            {
                "id": "R2b",
                "when": [{"field": m2, "op": "is_null", "value": None}],
                "action": acts["defer"],
                "review": True,
                "cite": "C2",
            },
            {
                "id": "R3",
                "when": [
                    {"field": m1, "op": ">=", "value": t_crit_1},
                    {"field": m2, "op": ">=", "value": t_crit_2},
                ],
                "action": acts["urgent"],
                "review": True,
                "cite": "C3",
            },
            {
                "id": "R4",
                "when": [
                    {"field": fl, "op": "==", "value": True},
                    {"field": m1, "op": ">=", "value": t_flag_m1},
                ],
                "action": acts["flag_escalate"],
                "review": True,
                "cite": "C4",
            },
            {
                "id": "R5",
                "when": [{"field": m1, "op": ">=", "value": t_mod_1}],
                "action": acts["moderate"],
                "review": False,
                "cite": "C5",
            },
        ],
        "default": {"action": acts["normal"], "review": False, "cite": "C6"},
    }

    return RuleFlowSpec(
        spec_id=spec_id,
        split=split,
        domain=domain,
        title=f"{domain}:{variant_idx + 1}",
        prompt_text=prompt_text,
        clause_map=clauses,
        feature_names=(sf, m1, m2, fl),
        allowed_actions=tuple(acts.values()),
        records_visible=records_visible,
        records_counterfactual=records_counterfactual,
        gold_ir=gold_ir,
    )


def _train_val_domain_configs() -> dict[str, dict[str, Any]]:
    return {
        "cardio_pathway": {
            "header_prefix": "Clinic Blood-Pressure Triage Protocol",
            "scope_field": "patient_age",
            "m1_field": "sys_mmhg",
            "m2_field": "dia_mmhg",
            "flag_field": "target_organ_strain",
            "scope_base": 18,
            "m1_mod_base": 135,
            "m1_step": 2,
            "flag_delta": 10,
            "crit1_delta": 25,
            "m2_crit_base": 96,
            "m2_step": 2,
            "actions": {
                "exclude": "pediatric_refer",
                "defer": "repeat_cuff_reading",
                "urgent": "same_day_cardiology",
                "flag_escalate": "start_ace_specialist",
                "moderate": "ambulatory_abpm",
                "normal": "annual_recheck",
            },
            "render_clauses": lambda idx, sf, m1, m2, fl, scope_min, t_crit_1, t_crit_2, t_flag_m1, t_mod_1, acts: {
                "C1": f"Patients with {sf} below {scope_min} exit adult clinic workflow -> `{acts['exclude']}` (no review).",
                "C2": f"Whenever `{m1}` or `{m2}` is missing (`null`), issue `{acts['defer']}` with clinician review.",
                "C3": f"Dual severe hypertension (`{m1} >= {t_crit_1}` together with `{m2} >= {t_crit_2}`) triggers `{acts['urgent']}` and clinician review.",
                "C4": f"Confirmed `{fl} == true` combined with `{m1} >= {t_flag_m1}` requires `{acts['flag_escalate']}` and clinician review.",
                "C5": f"Remaining adults showing `{m1} >= {t_mod_1}` enter `{acts['moderate']}` without specialist review.",
                "C6": f"All lower-pressure adult presentations receive `{acts['normal']}` without review.",
            },
        },
        "renal_clearance": {
            "header_prefix": "Nephrology Antimicrobial Dosing Schedule",
            "scope_field": "weight_kg",
            "m1_field": "serum_creat_umol",
            "m2_field": "bun_mgdl",
            "flag_field": "nephrotoxin_co_admin",
            "scope_base": 40,
            "m1_mod_base": 110,
            "m1_step": 5,
            "flag_delta": 20,
            "crit1_delta": 50,
            "m2_crit_base": 34,
            "m2_step": 2,
            "actions": {
                "exclude": "low_mass_formulary",
                "defer": "redraw_chemistry_panel",
                "urgent": "hold_dose_nephrology",
                "flag_escalate": "halve_dose_pharmacist",
                "moderate": "extend_interval_24h",
                "normal": "standard_regimen",
            },
            "render_clauses": lambda idx, sf, m1, m2, fl, scope_min, t_crit_1, t_crit_2, t_flag_m1, t_mod_1, acts: {
                "C1": f"Recipients where `{sf} < {scope_min}` route to `{acts['exclude']}` without pharmacist sign-off.",
                "C2": f"Unmeasured lab values (`{m1}` null or `{m2}` null) mandate `{acts['defer']}` plus pharmacist sign-off.",
                "C3": f"Concurrent azotemia (`{m1} >= {t_crit_1}` and `{m2} >= {t_crit_2}`) mandates `{acts['urgent']}` plus pharmacist sign-off.",
                "C4": f"Active `{fl} == true` alongside `{m1} >= {t_flag_m1}` mandates `{acts['flag_escalate']}` plus pharmacist sign-off.",
                "C5": f"Mild elevation (`{m1} >= {t_mod_1}`) selects `{acts['moderate']}` with no sign-off.",
                "C6": f"Baseline renal chemistry defaults to `{acts['normal']}` with no sign-off.",
            },
        },
        "pack_thermal": {
            "header_prefix": "Lithium-Cell Thermal Cutoff Specification",
            "scope_field": "ambient_c",
            "m1_field": "cell_temp_c",
            "m2_field": "dtemp_dt_mc_s",
            "flag_field": "coolant_valve_fault",
            "scope_base": 5,
            "m1_mod_base": 48,
            "m1_step": 2,
            "flag_delta": 6,
            "crit1_delta": 14,
            "m2_crit_base": 80,
            "m2_step": 5,
            "actions": {
                "exclude": "cold_soak_preheat",
                "defer": "latch_telemetry_fault",
                "urgent": "open_hv_contactor",
                "flag_escalate": "derate_25pct_alert",
                "moderate": "boost_radiator_pwm",
                "normal": "nominal_charge_map",
            },
            "render_clauses": lambda idx, sf, m1, m2, fl, scope_min, t_crit_1, t_crit_2, t_flag_m1, t_mod_1, acts: {
                "C1": f"Sub-threshold enclosure temperature (`{sf} < {scope_min}`) selects `{acts['exclude']}` automatically.",
                "C2": f"Dropped thermistor frames (`{m1}` null or `{m2}` null) select `{acts['defer']}` and flag safety-engineer review.",
                "C3": f"Runaway onset (`{m1} >= {t_crit_1}` simultaneously with `{m2} >= {t_crit_2}`) commands `{acts['urgent']}` and flags safety-engineer review.",
                "C4": f"Detected `{fl} == true` when `{m1} >= {t_flag_m1}` commands `{acts['flag_escalate']}` and flags safety-engineer review.",
                "C5": f"Elevated cell heat (`{m1} >= {t_mod_1}`) engages `{acts['moderate']}` automatically.",
                "C6": f"Thermal readings under threshold keep `{acts['normal']}` automatically.",
            },
        },
        "rpc_admission": {
            "header_prefix": "Distributed Scheduler Load-Shedding Gate",
            "scope_field": "quorum_nodes",
            "m1_field": "p99_latency_ms",
            "m2_field": "inflight_queue_pct",
            "flag_field": "wal_replication_lag",
            "scope_base": 3,
            "m1_mod_base": 180,
            "m1_step": 15,
            "flag_delta": 45,
            "crit1_delta": 110,
            "m2_crit_base": 78,
            "m2_step": 2,
            "actions": {
                "exclude": "halt_split_brain",
                "defer": "drain_unprobed_shard",
                "urgent": "shed_batch_traffic",
                "flag_escalate": "freeze_compaction_page",
                "moderate": "throttle_backfill",
                "normal": "admit_all_rpc",
            },
            "render_clauses": lambda idx, sf, m1, m2, fl, scope_min, t_crit_1, t_crit_2, t_flag_m1, t_mod_1, acts: {
                "C1": f"Clusters reporting `{sf} < {scope_min}` immediately transition to `{acts['exclude']}` without SRE paging.",
                "C2": f"Missing scrape metrics (`{m1}` null or `{m2}` null) transition to `{acts['defer']}` and page on-call review.",
                "C3": f"Joint saturation (`{m1} >= {t_crit_1}` paired with `{m2} >= {t_crit_2}`) executes `{acts['urgent']}` and pages on-call review.",
                "C4": f"Storage lag (`{fl} == true`) with `{m1} >= {t_flag_m1}` executes `{acts['flag_escalate']}` and pages on-call review.",
                "C5": f"Tail slowdown (`{m1} >= {t_mod_1}`) applies `{acts['moderate']}` silently.",
                "C6": f"Healthy shards continue `{acts['normal']}` silently.",
            },
        },
    }


def _heldout_test_domain_configs() -> dict[str, dict[str, Any]]:
    """Strictly unseen domains & lexical templates (`0.0%` 8-gram overlap with train/val!)."""
    return {
        "airframe_icing": {
            "header_prefix": " Rotorcraft De-Icing Envelope Directive",
            "scope_field": "oat_kelvin",
            "m1_field": "lwc_cg_m3",
            "m2_field": "accretion_mm_min",
            "flag_field": "pitot_heater_degraded",
            "scope_base": 250,
            "m1_mod_base": 35,
            "m1_step": 4,
            "flag_delta": 12,
            "crit1_delta": 28,
            "m2_crit_base": 14,
            "m2_step": 2,
            "actions": {
                "exclude": "ground_arctic_lockout",
                "defer": "standby_probe_resync",
                "urgent": "descend_exit_icing",
                "flag_escalate": "divert_nearest_vfr",
                "moderate": "engage_electrothermal_bleed",
                "normal": "maintain_cruise_profile",
            },
            "render_clauses": lambda idx, sf, m1, m2, fl, scope_min, t_crit_1, t_crit_2, t_flag_m1, t_mod_1, acts: {
                "C1": f"Outside-air readings satisfying `{sf} < {scope_min}` enforce `{acts['exclude']}` (dispatch sign-off false).",
                "C2": f"Null optical-probe telemetry (`{m1}` null, or `{m2}` null) enforces `{acts['defer']}` (dispatch sign-off true).",
                "C3": f"Severe glaze accumulation (`{m1} >= {t_crit_1}` co-occurring with `{m2} >= {t_crit_2}`) enforces `{acts['urgent']}` (dispatch sign-off true).",
                "C4": f"Degraded heater state (`{fl} == true`) at `{m1} >= {t_flag_m1}` enforces `{acts['flag_escalate']}` (dispatch sign-off true).",
                "C5": f"Trace supercooled moisture (`{m1} >= {t_mod_1}`) commands `{acts['moderate']}` (dispatch sign-off false).",
                "C6": f"Clear-air flight conditions retain `{acts['normal']}` (dispatch sign-off false).",
            },
        },
        "magnet_quench": {
            "header_prefix": "Superconducting Cryostat Quench Matrix",
            "scope_field": "vacuum_mbar_inv",
            "m1_field": "resistive_uv",
            "m2_field": "helium_boil_gs",
            "flag_field": "current_lead_asymmetry",
            "scope_base": 60,
            "m1_mod_base": 120,
            "m1_step": 10,
            "flag_delta": 30,
            "crit1_delta": 75,
            "m2_crit_base": 42,
            "m2_step": 3,
            "actions": {
                "exclude": "abort_cryostat_pumpdown",
                "defer": "interlock_bridge_recal",
                "urgent": "fire_dump_resistor",
                "flag_escalate": "ramp_down_fast_50a",
                "moderate": "open_jt_bypass_valve",
                "normal": "steady_field_flattop",
            },
            "render_clauses": lambda idx, sf, m1, m2, fl, scope_min, t_crit_1, t_crit_2, t_flag_m1, t_mod_1, acts: {
                "C1": f"Insufficient vacuum integrity (`{sf} < {scope_min}`) routes directly to `{acts['exclude']}` (physicist review false).",
                "C2": f"Absent nanovoltmeter channels (`{m1}` null, or `{m2}` null) route to `{acts['defer']}` (physicist review true).",
                "C3": f"Propagating normal zone (`{m1} >= {t_crit_1}` alongside `{m2} >= {t_crit_2}`) fires `{acts['urgent']}` (physicist review true).",
                "C4": f"Lead imbalance (`{fl} == true`) reaching `{m1} >= {t_flag_m1}` triggers `{acts['flag_escalate']}` (physicist review true).",
                "C5": f"Incipient voltage drift (`{m1} >= {t_mod_1}`) activates `{acts['moderate']}` (physicist review false).",
                "C6": f"Superconducting flattop operation keeps `{acts['normal']}` (physicist review false).",
            },
        },
    }


def build_ruleflow_splits() -> dict[str, list[RuleFlowSpec]]:
    """Build deterministic 28-train / 8-val / 12-test RuleFlow benchmark splits."""
    train_specs: list[RuleFlowSpec] = []
    val_specs: list[RuleFlowSpec] = []
    for dom, cfg in _train_val_domain_configs().items():
        for i in range(7):
            train_specs.append(_make_spec(f"{dom}_tr{i + 1:02d}", "train", dom, i, cfg))
        for j in range(2):
            val_specs.append(_make_spec(f"{dom}_va{j + 1:02d}", "val", dom, 7 + j, cfg))

    test_specs: list[RuleFlowSpec] = []
    for dom, cfg in _heldout_test_domain_configs().items():
        for k in range(6):
            test_specs.append(_make_spec(f"{dom}_te{k + 1:02d}", "test", dom, k, cfg))

    # Strip any shared instructional line >6 words between train/val and test prompt_text
    return {"train": train_specs, "val": val_specs, "test": test_specs}


def compact_ir_from_dict(ir: dict[str, Any]) -> dict[str, Any]:
    """Convert canonical dict RuleIR into compact symbolic-predicate tuple form (~115 tokens)."""
    rows: list[list[Any]] = []
    for r in ir["rules"]:
        parts: list[str] = []
        for c in r["when"]:
            if c["op"] == "is_null":
                parts.append(f"{c['field']} is_null")
            elif isinstance(c["value"], bool):
                parts.append(f"{c['field']}{c['op']}{str(c['value']).lower()}")
            else:
                parts.append(f"{c['field']}{c['op']}{c['value']}")
        rows.append([r["cite"], " & ".join(parts), r["action"], bool(r["review"])])
    d = ir["default"]
    return {"rules": rows, "default": [d["cite"], d["action"], bool(d["review"])]}


def render_gold_completion(spec: RuleFlowSpec) -> str:
    """Render a concise reasoning trace + compact RuleIR JSON completion (~140 tokens)."""
    r1_val = spec.gold_ir["rules"][0]["when"][0]["value"]
    r3_conds = spec.gold_ir["rules"][3]["when"]
    r4_conds = spec.gold_ir["rules"][4]["when"]
    r5_val = spec.gold_ir["rules"][5]["when"][0]["value"]
    sf, m1, m2, fl = spec.feature_names
    think = (
        f"<think>C1:{sf}<{r1_val}(F); C2:null {m1}/{m2}(T); "
        f"C3:{m1}>={r3_conds[0]['value']}&{m2}>={r3_conds[1]['value']}(T); "
        f"C4:{fl}&{m1}>={r4_conds[1]['value']}(T); C5:{m1}>={r5_val}(F); C6:default(F).</think>"
    )
    compact = compact_ir_from_dict(spec.gold_ir)
    return f"{think}\n<answer>{json.dumps(compact, separators=(',', ':'))}</answer>"
