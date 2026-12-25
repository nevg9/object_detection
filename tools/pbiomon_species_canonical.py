#!/usr/bin/env python3
"""Canonical Species 2000 normalization, reserve-based splits, and legacy head mapping."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re

from pbiomon_classes import UNKNOWN

DEFAULT_CANONICAL_CONFIG = Path(__file__).resolve().parents[1] / "process_data" / "pbiomon_species_canonical.json"
PREFIX_RE = re.compile(r"([A-Za-z]{2,8}\d+[A-Za-z0-9]*)")


@dataclass(frozen=True)
class CanonicalSpeciesRules:
    version: str
    species_aliases: dict
    location_splits: dict
    collapse_attributes_species: frozenset
    excluded_species: frozenset
    taxonomy_parent: dict
    legacy_weight_priority: dict
    config_path: Path | None = None

    def parent_for(self, canonical_species: str) -> str:
        return self.taxonomy_parent.get(canonical_species, canonical_species)

    def extract_prefix(self, source_name: str | None) -> str | None:
        if not source_name:
            return None
        stem = Path(str(source_name)).name
        head = stem.split("-", 1)[0].strip().upper()
        if head:
            return head
        match = PREFIX_RE.search(stem)
        return match.group(1).upper() if match else None

    def resolve_species(self, species_name: str, *, source_name: str | None = None) -> tuple[str | None, str]:
        """Resolve raw species name to (canonical_species | None, reason)."""
        name = species_name.strip() if isinstance(species_name, str) else ""
        if not name:
            raise ValueError(f"Empty species name: {species_name!r}")
        if name in self.excluded_species:
            return None, "excluded_non_target_species"
        if name in self.location_splits:
            spec = self.location_splits[name]
            prefix = self.extract_prefix(source_name)
            mapping = spec["prefix_to_species"]
            if prefix is not None and prefix in mapping:
                resolved = mapping[prefix]
                resolved = self.species_aliases.get(resolved, resolved)
                if resolved in self.excluded_species:
                    return None, "excluded_non_target_species"
                return resolved, f"location_split:{prefix}"
            policy = spec.get("on_unknown_prefix", "error")
            if policy == "error":
                raise ValueError(
                    f"Composite species {name!r} has unregistered station prefix {prefix!r} "
                    f"(source={source_name!r}); add it to {self.config_path or 'canonical config'}"
                )
            return name, "location_split_fallback"
        mapped = self.species_aliases.get(name, name)
        if mapped in self.excluded_species:
            return None, "excluded_non_target_species"
        return mapped, ("alias_merged" if mapped != name else "exact")

    def resolve_class_tuple(
        self,
        species_name: str,
        gender: str | None,
        age: str | None,
        *,
        source_name: str | None = None,
    ) -> tuple[tuple[str, str | None, str | None] | None, str]:
        canonical, reason = self.resolve_species(species_name, source_name=source_name)
        if canonical is None:
            return None, reason
        if canonical in self.collapse_attributes_species:
            return (canonical, None, None), reason
        return (canonical, gender, age), reason


def format_class_name(species: str, gender: str | None, age: str | None) -> str:
    return "".join(value for value in (species, gender, age) if value not in (None, "", UNKNOWN))


def load_canonical_rules(path: Path | None = None) -> CanonicalSpeciesRules:
    target = Path(path) if path is not None else DEFAULT_CANONICAL_CONFIG
    raw = json.loads(target.read_bytes())
    aliases = {str(k).strip(): str(v).strip() for k, v in raw.get("species_aliases", {}).items()}
    # Validate no chained/cyclic alias ambiguity.
    for src, dst in aliases.items():
        if not src or not dst:
            raise ValueError(f"Invalid empty alias entry: {src!r} -> {dst!r}")
        if src == dst:
            raise ValueError(f"Self-referential alias: {src!r}")
        if dst in aliases:
            raise ValueError(f"Chained species alias is not allowed: {src!r} -> {dst!r} -> {aliases[dst]!r}")
    location_splits = {}
    for sp, spec in raw.get("location_splits", {}).items():
        norm_map = {str(k).strip().upper(): str(v).strip() for k, v in spec.get("prefix_to_species", {}).items()}
        location_splits[str(sp).strip()] = {
            "prefix_to_species": norm_map,
            "on_unknown_prefix": spec.get("on_unknown_prefix", "error"),
        }
    return CanonicalSpeciesRules(
        version=str(raw.get("version", "custom")),
        species_aliases=aliases,
        location_splits=location_splits,
        collapse_attributes_species=frozenset(str(x).strip() for x in raw.get("collapse_attributes_species", ())),
        excluded_species=frozenset(str(x).strip() for x in raw.get("excluded_species", ())),
        taxonomy_parent={str(k).strip(): str(v).strip() for k, v in raw.get("taxonomy_parent", {}).items()},
        legacy_weight_priority={
            str(k).strip(): [str(item).strip() for item in v]
            for k, v in raw.get("legacy_weight_priority", {}).items()
        },
        config_path=target.resolve(),
    )


def build_canonical_registry(
    observed_class_keys,
    legacy_registry,
    rules: CanonicalSpeciesRules,
    *,
    legacy_class_image_counts: dict | None = None,
    species_ids_by_species: dict | None = None,
):
    """Build a compact, contiguous canonical class registry with Strategy-A legacy head provenance."""
    legacy_counts = legacy_class_image_counts or {}
    sp_ids_map = species_ids_by_species or {}

    # Map every legacy class entry to the canonical class key(s) it can initialize.
    # For location-split composite legacy classes (e.g., 羚牛(扭角羚)), they can act as fallback
    # legacy weight sources for any of their destination species if no direct legacy class exists.
    candidates_by_key = defaultdict(list)
    for row in legacy_registry:
        old_id = int(row["id"])
        old_species = row["species"]
        old_gender = row["gender"]
        old_age = row["age"]
        if old_species in rules.excluded_species:
            continue
        if old_species in rules.location_splits:
            destinations = sorted(set(rules.location_splits[old_species]["prefix_to_species"].values()))
        else:
            mapped, _ = rules.resolve_species(old_species)
            destinations = [mapped] if mapped is not None else []
        for dest in destinations:
            if dest in rules.collapse_attributes_species:
                canon_key = (dest, None, None)
            else:
                canon_key = (dest, old_gender, old_age)
            candidates_by_key[canon_key].append(row)

    def pick_legacy_source(canon_key):
        cands = candidates_by_key.get(canon_key)
        if not cands:
            return None, []
        species = canon_key[0]
        prio = rules.legacy_weight_priority.get(species, [species])
        prio_rank = {sp: i for i, sp in enumerate(prio)}

        def rank(row):
            sp_rank = prio_rank.get(row["species"], len(prio_rank))
            count = int(legacy_counts.get(int(row["id"]), legacy_counts.get(str(row["id"]), 0)))
            # Prefer configured species priority, then higher legacy image count,
            # then generic (无法区分/成体 or None) before narrower traits, then lower old_id.
            trait_rank = 0 if (row["gender"] in (None, UNKNOWN) and row["age"] in (None, "成体")) else 1
            return (sp_rank, -count, trait_rank, int(row["id"]))

        ordered = sorted(cands, key=rank)
        best = ordered[0]
        merged_ids = sorted({int(r["id"]) for r in ordered})
        return best, merged_ids

    staged = []
    for key in sorted(set(observed_class_keys), key=lambda k: (k[0], "" if k[1] is None else k[1], "" if k[2] is None else k[2])):
        species, gender, age = key
        name = format_class_name(species, gender, age)
        best, merged_ids = pick_legacy_source(key)
        staged.append({
            "key": key,
            "name": name,
            "species": species,
            "gender": gender,
            "age": age,
            "taxonomy_parent": rules.parent_for(species),
            "source_legacy_id": int(best["id"]) if best is not None else None,
            "source_legacy_name": best["name"] if best is not None else None,
            "merged_legacy_ids": merged_ids,
        })

    # Keep inherited legacy classes first (in original legacy ID order), followed by newly added classes.
    staged.sort(key=lambda item: (
        0 if item["source_legacy_id"] is not None else 1,
        item["source_legacy_id"] if item["source_legacy_id"] is not None else 10**9,
        item["name"],
    ))

    entries = []
    seen_names = set()
    by_key = {}
    for new_id, item in enumerate(staged):
        if item["name"] in seen_names:
            raise ValueError(f"Canonical display name collision: {item['name']}")
        seen_names.add(item["name"])
        entry = {
            "id": new_id,
            "name": item["name"],
            "species": item["species"],
            "gender": item["gender"],
            "age": item["age"],
            "taxonomy_parent": item["taxonomy_parent"],
            "source_legacy_id": item["source_legacy_id"],
            "source_legacy_name": item["source_legacy_name"],
            "merged_legacy_ids": item["merged_legacy_ids"],
        }
        sp_ids = sorted(sp_ids_map.get(item["species"], ()))
        if sp_ids:
            entry["species_ids"] = sp_ids
        entries.append(entry)
        by_key[item["key"]] = new_id
    return entries, by_key
