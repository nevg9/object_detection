#!/usr/bin/env python3
"""Index source identities and unresolved annotations for a versioned Pbiomon export."""

import argparse
from collections import Counter
import datetime as dt
import gzip
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import sqlite3

from pbiomon_sync import annotation_bundle, digest as bundle_digest, resource_key


def emit(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def photo_identities(db, stream, counts):
    for key, sha, size, path, saved, metadata, geometry in db.execute("""
        SELECT resource_key, sha256, byte_size, file_path, saved_revision, metadata_json, media_json
          FROM resources
         WHERE resource_type='PHOTO' AND status='done'
         ORDER BY resource_id
    """):
        data = json.loads(metadata)
        filename = data.get("fileName")
        monitor_unit = data.get("monitorUnitId")
        captured = data.get("capturedAt")
        counts["photos"] += 1
        if not (monitor_unit and captured):
            counts["photos_without_monitor_or_timestamp"] += 1
        emit(stream, {
            "resource_key": key, "media_sha256": sha, "bytes": size, "media_path": path,
            "saved_revision": saved, "filename_stem": Path(filename).stem.casefold() if filename else None,
            "monitor_unit": monitor_unit, "captured_at": captured,
            "orientation": json.loads(geometry or "{}").get("exif_orientation"),
        })


def box_links_present(boxes, attributes):
    if not isinstance(attributes, list):
        return False
    return all(type(link) is int and 0 <= link < len(attributes)
               for link in (box.get("attributeIndex") for box in boxes))


def annotation_reviews(db, stream, counts, value_counts):
    query = """
        SELECT a.resource_type, r.resource_key, r.sha256, r.annotation_path,
               r.saved_revision, r.width, r.height, a.species_id, a.species_name,
               a.annotation_hash, a.source_page, a.annotation_json
          FROM annotations a JOIN resources r USING(resource_type, resource_id)
         WHERE r.status='done'
         ORDER BY a.resource_type, a.resource_id, a.species_id
    """
    for row in db.execute(query):
        kind, key, sha, bundle, revision, width, height, species, name, version, page, payload = row
        final = json.loads(payload)["finalIdentification"]
        attribute_status = "present"
        attributes = final.get("attributes")
        if "attributes" not in final:
            attribute_status = "missing"
        elif attributes is None:
            attribute_status = "null"
        elif not attributes:
            attribute_status = "empty"
        attributes = attributes or []
        boxes = final["boxes"]
        reasons = []
        source_units = Counter()
        for box in boxes:
            is_ai = box.get("isAI")
            source = "ai" if is_ai is True else "manual" if is_ai is False else "unspecified"
            unit = box.get("coordinateUnit") or "UNSPECIFIED"
            source_units[f"{source}:{unit}"] += 1
        counts[f"{kind}:records"] += 1
        counts[f"{kind}:boxes"] += len(boxes)
        for group, count in source_units.items():
            counts[f"{kind}:box:{group}"] += count
        if not boxes:
            reasons.append("missing_boxes")
        else:
            if any(group.endswith((":UNKNOWN", ":UNSPECIFIED")) for group in source_units):
                reasons.append("coordinate_contract_required")
            if not box_links_present(boxes, attributes):
                if len(boxes) == 1 and len(attributes) == 1:
                    reasons.append("single_box_and_item_review")
                else:
                    reasons.append("box_to_attribute_link_review")
            if kind == "VIDEO":
                reasons.append("decoded_frame_and_geometry_review")
        if attribute_status != "present":
            reasons.append("identification_items_" + attribute_status)
        elif any(not item.get("age") or not item.get("gender") for item in attributes):
            reasons.append("incomplete_age_or_gender")
        for item in attributes:
            for field in ("age", "gender"):
                value_counts[field][json.dumps(item.get(field), ensure_ascii=False)] += 1
        for reason in reasons:
            counts[f"{kind}:review:{reason}"] += 1
        emit(stream, {
            "type": kind, "resource_key": key, "species_id": species, "species_name": name,
            "media_sha256": sha, "media_dimensions": [width, height],
            "annotation_sha256": version, "saved_revision": revision, "bundle_path": bundle,
            "source_page": page, "box_count": len(boxes), "attribute_count": len(attributes),
            "attribute_status": attribute_status,
            "box_source_units": source_units, "reasons": reasons,
        })


def source_frame_index(kind, annotations, pending):
    frames = {None: []} if kind == "PHOTO" else {}
    unlocated = []
    for annotation in annotations:
        for offset, box in enumerate(annotation["boxes"]):
            ref = {"species_id": annotation["species_id"], "box_index": offset}
            if kind == "VIDEO":
                frame_id = box.get("frameId")
                if type(frame_id) is not int or frame_id < 0:
                    unlocated.append(ref)
                    continue
                ref["source_ts_ms"] = box.get("tsMs")
            else:
                frame_id = None
            frames.setdefault(frame_id, []).append(ref)
    if unlocated:
        pending.add("unlocated_video_boxes")
    if kind == "VIDEO":
        for refs in frames.values():
            times = [ref["source_ts_ms"] for ref in refs]
            valid = {time for time in times if type(time) is int and time >= 0}
            if any(type(time) is not int or time < 0 for time in times):
                pending.add("unresolved_video_box_timestamps")
            if len(valid) > 1:
                pending.add("conflicting_video_box_timestamps")
    return [{"frame_id": index, "source_box_refs": frames[index]} for index in sorted(frames)], unlocated


def review_requests(db, archive, stream, counts):
    db.row_factory = sqlite3.Row
    rows = db.execute("""
        SELECT r.resource_type, r.resource_id, r.resource_key, r.metadata_json, r.status,
               r.file_path, r.sha256, r.byte_size, r.width, r.height, r.media_json,
               r.annotation_revision, r.saved_revision, r.annotation_dirty,
               a.species_id, a.species_name, a.annotation_json, a.annotation_hash,
               a.first_seen_at, a.changed_at, a.source_page
          FROM resources r LEFT JOIN annotations a USING(resource_type, resource_id)
         WHERE r.status='done'
         ORDER BY r.resource_type, r.resource_id, a.species_id
    """)
    for (kind, uid), batch in groupby(rows, key=lambda row: (row["resource_type"], row["resource_id"])):
        group = list(batch)
        resource = group[0]
        key = resource["resource_key"]
        media_sha = resource["sha256"]
        if key != resource_key(kind, uid):
            raise ValueError(f"Resource key does not match the archive identity: {key}")
        source_rows = [row for row in group if row["species_id"] is not None]
        bundle = annotation_bundle(resource, source_rows)
        version = bundle_digest(bundle)
        relative = Path("raw/annotations") / kind / key[:2] / key / (version + ".json")
        pending = {"whole_frame_coverage_review"}
        if resource["annotation_dirty"] or resource["saved_revision"] != resource["annotation_revision"]:
            pending.add("archive_revision_pending")
        elif not (archive / relative).is_file():
            pending.add("immutable_bundle_missing")
        if not media_sha or not resource["file_path"]:
            pending.add("media_identity_missing")
        if not source_rows:
            pending.add("missing_final_identification")
        source_annotations = []
        box_count = 0
        for row, raw in zip(source_rows, bundle["annotations"]):
            if raw["speciesId"] != row["species_id"] or bundle_digest(raw) != row["annotation_hash"]:
                pending.add("source_annotation_identity_mismatch")
            final = raw["finalIdentification"]
            boxes = final["boxes"]
            box_count += len(boxes)
            if boxes:
                if not box_links_present(boxes, final.get("attributes")):
                    pending.add("box_to_attribute_link_review")
                if any(not box.get("coordinateUnit") or box["coordinateUnit"] == "UNKNOWN" for box in boxes):
                    pending.add("coordinate_contract_required")
            else:
                pending.add("missing_boxes")
            if "attributes" not in final:
                pending.add("identification_items_missing")
            elif final["attributes"] is None:
                pending.add("identification_items_null")
            elif not final["attributes"]:
                pending.add("identification_items_empty")
            elif any(not item.get("age") or not item.get("gender") for item in final["attributes"]):
                pending.add("incomplete_age_or_gender")
            source_annotations.append({
                "species_id": row["species_id"], "species_name": row["species_name"],
                "annotation_sha256": row["annotation_hash"], "source_page": row["source_page"],
                **{field: final[field] for field in ("id", "boxes", "attributes", "remarks") if field in final},
            })
        frames, unlocated = source_frame_index(kind, source_annotations, pending)
        if kind == "VIDEO" and box_count:
            pending.add("decoded_frame_and_geometry_review")
        counts[f"{kind}:resources"] += 1
        counts[f"{kind}:resources_with_boxes"] += int(box_count > 0)
        counts[f"{kind}:annotation_records"] += len(source_annotations)
        counts[f"{kind}:box_occurrences"] += box_count
        counts[f"{kind}:indexed_video_frames"] += len(frames) if kind == "VIDEO" else 0
        counts[f"{kind}:unlocated_box_occurrences"] += len(unlocated)
        for reason in pending:
            counts[f"{kind}:request:{reason}"] += 1
        emit(stream, {
            "approval_header": {
                "type": kind, "resource_id": uid, "media_sha256": media_sha, "bundle_sha256": version,
            },
            "resource_key": key, "bundle_path": str(relative), "saved_revision": resource["saved_revision"],
            "source_file": resource["file_path"], "resource_dimensions": [resource["width"], resource["height"]],
            "exif_orientation": json.loads(resource["media_json"] or "{}").get("exif_orientation"),
            "monitor_unit": bundle["resource"].get("monitorUnitId"), "captured_at": bundle["resource"].get("capturedAt"),
            "source_annotations": source_annotations, "source_frames": frames,
            "unlocated_source_boxes": unlocated, "pending": sorted(pending),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--review-requests", action="store_true",
                        help="Index all archived media by immutable bundle and source box and item indices")
    args = parser.parse_args()
    archive = args.archive.resolve()
    out = args.out.resolve()
    if out == archive or archive in out.parents:
        parser.error("--out must be outside the source archive")
    os.umask(0o077)
    out.mkdir(mode=0o700, exist_ok=False)
    counts = Counter()
    values = {"age": Counter(), "gender": Counter()}
    files = {}
    with sqlite3.connect(
        (archive / "state/state.sqlite").as_uri() + "?mode=ro", uri=True, timeout=10,
    ) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        run = db.execute(
            "SELECT run_id, status, end_date, finished_at FROM runs ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        exports = (
            ("photo-identities.jsonl.gz", lambda stream: photo_identities(db, stream, counts)),
            ("annotation-reviews.jsonl.gz", lambda stream: annotation_reviews(db, stream, counts, values)),
        )
        if args.review_requests:
            exports = (("review-requests.jsonl.gz", lambda stream: review_requests(db, archive, stream, counts)),)
        for name, export in exports:
            part = out / (name + ".partial")
            with gzip.open(part, "wt", compresslevel=1, encoding="utf-8") as stream:
                export(stream)
            files[name] = digest(part)
            part.rename(out / name)
    receipt = {
        "status": "review_requests_prepared" if args.review_requests else "indexed",
        "archive": str(archive), "source_run": run,
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "box_and_attribute_identity": "zero-based indices in finalIdentification arrays, keyed by annotation_sha256",
        "counts": dict(counts), "files": files,
    }
    if args.review_requests:
        receipt["scope"] = "Archived media and original annotation references requiring frame and object review"
    else:
        receipt["attribute_values_as_json"] = values
    temporary = out / "receipt.json.partial"
    temporary.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.rename(out / "receipt.json")


if __name__ == "__main__":
    main()
