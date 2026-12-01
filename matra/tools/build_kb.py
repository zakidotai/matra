"""Link composition and property predictions into a composition-property CSV.

Port of MatSKRAFT notebooks 2, 3, and 5 (production path only).
"""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from ..config import get_config
from ..progress import begin_step, end_step
from ..registry import tool

CompTuple = Tuple


def sort_comp(single_list_comp):
    return sorted(single_list_comp, key=lambda x: x[0])


def detect_table_orientation(composition):
    orientation_results = {}
    grouped = defaultdict(list)
    for entry in composition:
        grouped[tuple(entry[0].split("_")[:2])].append(entry)
    for key, entries in grouped.items():
        row_count = defaultdict(int)
        col_count = defaultdict(int)
        for entry in entries:
            parts = entry[0].split("_")
            row_count[int(parts[2])] += 1
            col_count[int(parts[3])] += 1
        dominant_row = max(row_count, key=row_count.get)
        dominant_col = max(col_count, key=col_count.get)
        if row_count[dominant_row] > col_count[dominant_col]:
            orientation_results[key] = "Row oriented"
        else:
            orientation_results[key] = "Column oriented"
    return orientation_results


def find_occ(ini_str, sub_str, occ):
    val = -1
    for _ in range(occ):
        val = ini_str.find(sub_str, val + 1)
    return val


def find_gid_prop(prop, orient):
    if orient == "col":
        return prop[0][: find_occ(prop[0], "_", 3)]
    if orient == "row":
        locpe = find_occ(prop[0], "_", 3)
        locpi = find_occ(prop[0], "_", 2)
        return prop[0][:locpi] + "_" + prop[0][locpe + 1]
    raise ValueError(f"No orientation assigned for {prop[0]}")


def assign_prop_orient(prop_split: dict) -> None:
    for i in range(len(prop_split["ret_comp_pred"])):
        row_label = prop_split["ret_comp_pred"][i]["pred_row_label"]
        col_label = prop_split["ret_comp_pred"][i]["pred_col_label"]
        count_col = sum(1 for element in col_label if element >= 2)
        count_row = sum(1 for element in row_label if element >= 2)
        prop_split["ret_comp_pred"][i]["prop_orient"] = "col" if count_col >= count_row else "row"


def _flatten_pred_tuples(pred_tuples_nested: Sequence) -> list:
    out = []
    for tup in pred_tuples_nested:
        if any(tup):
            out += tup
    return [t for t in out if any(t)]


def prepare_materials(composition) -> List[list]:
    if isinstance(composition, (str, Path)):
        composition = pickle.load(open(composition, "rb"))
    flat = _flatten_pred_tuples(composition["pred_tuples"])
    grouped = {}
    for tup in flat:
        grouped.setdefault(tup[0], []).append(tup)
    return list(grouped.values())


def detect_orientation(pred_materials: List[list]) -> dict:
    flattened = [tup for group in pred_materials for tup in group]
    return detect_table_orientation(flattened)


def conn_pred_tuples_no_id(pii_tid_list, prop_res, res_discomat, result_dict):
    id_list, orig_id_list, proxy_id_list, comp_list, prop_list = [], [], [], [], []
    matched_id_set = set()
    for pii_tid in pii_tid_list:
        try:
            ind = prop_res["test"]["identifier"].index(pii_tid)
            inde = res_discomat["identifier"].index(pii_tid)
        except ValueError:
            continue
        pred_prop_tuples = result_dict[pii_tid]
        pred_comp_tuples = res_discomat["pred_tuples"][inde]
        prop_orient = prop_res["test"]["ret_comp_pred"][ind]["prop_orient"]
        for comp in pred_comp_tuples:
            gid_comp = find_gid_prop(comp, prop_orient)
            for prop in pred_prop_tuples:
                gid_prop = find_gid_prop(prop, prop_orient)
                if gid_comp != gid_prop:
                    continue
                matched_id_set.add(pii_tid)
                if gid_comp not in id_list:
                    id_list.append(gid_comp)
                    pparts = prop[0].split("_")
                    orig_id_list.append(pparts[-1] if len(pparts) == 5 else "")
                    proxy_id = gid_prop.split("_")[-1]
                    if prop_orient == "col":
                        proxy_idf = f"{pii_tid[0]}_{pii_tid[1]}_R_{int(proxy_id) + 1}"
                    else:
                        proxy_idf = f"{pii_tid[0]}_{pii_tid[1]}_C_{int(proxy_id) + 1}"
                    proxy_id_list.append(proxy_idf)
                    comp_list.append([])
                    prop_list.append([])
                insert_ind = id_list.index(gid_comp)
                if comp[1:] not in comp_list[insert_ind]:
                    comp_list[insert_ind].append(comp[1:])
                if prop[1:] not in prop_list[insert_ind]:
                    prop_list[insert_ind].append(prop[1:])
    mismatch_id_set = set(pii_tid_list) - matched_id_set
    return id_list, orig_id_list, proxy_id_list, comp_list, prop_list, mismatch_id_set


def _pii_tid_sets(comp_flat, prop_flat):
    pred_comp_pii, pred_prop_pii = [], []
    for tup in comp_flat:
        parts = tup[0].split("_")
        pii_tid = (parts[0], int(parts[1]))
        if pii_tid not in pred_comp_pii:
            pred_comp_pii.append(pii_tid)
    for tup in prop_flat:
        parts = tup[0].split("_")
        pii_tid = (parts[0], int(parts[1]))
        if pii_tid not in pred_prop_pii:
            pred_prop_pii.append(pii_tid)
    both = list(set(pred_comp_pii) & set(pred_prop_pii))
    only_comp = list(set(pred_comp_pii) - set(both))
    only_prop = list(set(pred_prop_pii) - set(both))
    return both, only_comp, only_prop


def construct_database(composition_pkl, orientation, property_pkl, journal_name: str = "query") -> pd.DataFrame:
    res_discomat = pickle.load(open(composition_pkl, "rb")) if isinstance(composition_pkl, (str, Path)) else composition_pkl
    prop_res = pickle.load(open(property_pkl, "rb")) if isinstance(property_pkl, (str, Path)) else property_pkl
    if "infer" in prop_res and "test" not in prop_res:
        prop_res["test"] = prop_res.pop("infer")

    pred_comp = _flatten_pred_tuples(res_discomat["pred_tuples"])
    pred_prop = prop_res["test"]["pred_tuples"]
    assign_prop_orient(prop_res["test"])
    both, only_comp, only_prop = _pii_tid_sets(pred_comp, pred_prop)
    result_dict = defaultdict(list)
    for tup in pred_prop:
        parts = tup[0].split("_")
        result_dict[(parts[0], int(parts[1]))].append(tup)

    id_list, orig_id_list, proxy_id_list, comp_list, prop_list, _ = conn_pred_tuples_no_id(
        both, prop_res, res_discomat, result_dict
    )

    rows = []
    for index in range(len(id_list)):
        parts = id_list[index].split("_")
        for prop_single in prop_list[index]:
            rows.append(
                [parts[0], [int(parts[1]) + 1], orig_id_list[index], proxy_id_list[index], sort_comp(comp_list[index]), prop_single]
            )
    start_search = len(rows)

    for pii_tid in only_comp:
        try:
            inde = res_discomat["identifier"].index(pii_tid)
        except ValueError:
            continue
        pred_comp_tuples = res_discomat["pred_tuples"][inde]
        pii_tid_w = f"{pii_tid[0]}_{pii_tid[1]}"
        material = {}
        for t in pred_comp_tuples:
            material.setdefault(t[0], []).append(t[1:])
        for key, comps in material.items():
            parts = key.split("_")
            my_id = parts[-1] if len(parts) == 6 else ""
            orient = orientation.get((parts[0], parts[1]), "Column oriented")
            if orient == "Row oriented":
                proxy_id = f"{pii_tid_w}_C_{int(parts[3]) + 1}"
            else:
                proxy_id = f"{pii_tid_w}_R_{int(parts[2]) + 1}"
            rows.append([parts[0], [int(parts[1]) + 1], my_id, proxy_id, comps, ()])
    end_search = len(rows)

    for pii_tid in only_prop:
        try:
            inde = prop_res["test"]["identifier"].index(pii_tid)
        except ValueError:
            continue
        pred_prop_tuples = result_dict[pii_tid]
        pii_tid_w = f"{pii_tid[0]}_{pii_tid[1]}"
        prop_orient = prop_res["test"]["ret_comp_pred"][inde]["prop_orient"]
        for tup in pred_prop_tuples:
            parts = tup[0].split("_")
            my_id = parts[-1] if len(parts) == 5 else ""
            if prop_orient == "row":
                proxy_id = f"{pii_tid_w}_C_{int(parts[3]) + 1}"
            else:
                proxy_id = f"{pii_tid_w}_R_{int(parts[2]) + 1}"
            rows.append([pii_tid[0], [int(pii_tid[1]) + 1], my_id, proxy_id, [], (tup[1], tup[2], tup[3])])

    deletion = set()
    added = []
    for comp_ind in range(start_search, end_search):
        for prop_ind in range(end_search, len(rows)):
            if (
                rows[comp_ind][0] == rows[prop_ind][0]
                and rows[comp_ind][1] != rows[prop_ind][1]
                and rows[comp_ind][2] == rows[prop_ind][2]
                and rows[comp_ind][2] != ""
            ):
                added.append(
                    [rows[comp_ind][0], rows[comp_ind][1] + rows[prop_ind][1], rows[comp_ind][2], "", rows[comp_ind][4], rows[prop_ind][5]]
                )
                deletion.add(comp_ind)
                deletion.add(prop_ind)
    inter_n = len(added)
    len_bef = len(rows)
    prop_del = sum(1 for e in deletion if e >= end_search)
    for index in sorted(deletion, reverse=True):
        del rows[index]
    rows = rows[:start_search] + added + rows[start_search:]

    deletion2 = []
    added2 = []
    n_only_prop = len_bef - end_search - prop_del
    for prop_ind in range(len(rows) - n_only_prop, len(rows)):
        for comp_ind in range(0, start_search):
            if (
                rows[comp_ind][0] == rows[prop_ind][0]
                and rows[comp_ind][1] != rows[prop_ind][1]
                and rows[comp_ind][2] == rows[prop_ind][2]
                and rows[comp_ind][2] != ""
            ):
                added2.append(
                    [rows[comp_ind][0], rows[comp_ind][1] + rows[prop_ind][1], rows[comp_ind][2], "", rows[comp_ind][4], rows[prop_ind][5]]
                )
                deletion2.append(prop_ind)
                break
    for index in sorted(deletion2, reverse=True):
        del rows[index]
    rows = rows[: start_search + inter_n] + added2 + rows[start_search + inter_n :]

    df = pd.DataFrame(rows, columns=["Article PII", "Table No.", "ID", "Proxy_ID", "Composition", "Property"])
    df["Journal_Name"] = journal_name
    return df


@tool(
    name="build_database",
    description="Link composition and property GNN outputs into a composition-property CSV.",
    parameters={
        "type": "object",
        "properties": {
            "composition_pkl": {"type": "string"},
            "property_pkl": {"type": "string"},
            "slug": {"type": "string"},
            "journal_name": {"type": "string"},
            "output_csv": {"type": "string"},
        },
        "required": ["composition_pkl", "property_pkl", "slug"],
    },
)
def build_database(
    composition_pkl: str,
    property_pkl: str,
    slug: str,
    journal_name: Optional[str] = None,
    output_csv: Optional[str] = None,
) -> dict:
    cfg = get_config()
    begin_step("build_database", slug)
    materials = prepare_materials(composition_pkl)
    orientation = detect_orientation(materials)
    df = construct_database(composition_pkl, orientation, property_pkl, journal_name or slug)
    csv_path = Path(output_csv) if output_csv else cfg.query_dir(slug) / f"{slug}_composition_property.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    pkls = cfg.query_dir(slug) / "pkls"
    pkls.mkdir(parents=True, exist_ok=True)
    pickle.dump(orientation, open(pkls / "composition_orientation_pred.pkl", "wb"))
    end_step("build_database", f"{len(df)} rows -> {csv_path}")
    return {
        "success": True,
        "csv_path": str(csv_path),
        "n_rows": int(len(df)),
        "error": None,
    }
