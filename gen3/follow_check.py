"""Offline preview and saved-pose geometry screening. Does not contact a robot."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import struct
import time

import numpy as np
from google.protobuf.json_format import MessageToDict

from follow_core import (PreviewLimits, VelocityPreview, camera_geometry,
                         follow_target, kortex_preview_message, part_in_base, teach_offset)


def verify_sources():
    folder = Path(__file__).parent / "third_party" / "references"
    manifest = json.loads((folder / "sources.json").read_text(encoding="utf-8-sig"))
    for source in manifest:
        digest = hashlib.sha256((folder / source["file"]).read_bytes()).hexdigest()
        if digest != source["sha256"]:
            raise ValueError(f"Reference source changed: {source['file']}")
    return manifest


def synthetic_preview():
    """Fully synthetic geometry; no asynchronous hardware logs are combined."""
    T_G_C = np.eye(4)
    T_G_C[:3, :3] = np.diag([-1., -1., 1.])
    T_G_C[:3, 3] = [0, .05, -.1]  # Synthetic mount, NOT Gen3 calibration.
    T_O_P = np.eye(4)
    T_O_P[:3, 3] = [.09, .07, .019]
    T_C_O = np.eye(4)
    T_C_O[:3, 3] = [-.09, -.07, .581]
    initial = part_in_base(np.eye(4), T_G_C, T_C_O, T_O_P)
    offset = teach_offset(initial, np.eye(4))
    moved = initial.copy()
    moved[0, 3] += .01  # Part +10 mm in base X -> target TCP +10 mm in base X.
    target = follow_target(moved, offset)
    preview = VelocityPreview()
    preview.reset(10.)
    decision = preview.step(target, np.eye(4), observation_at=10.01,
                            feedback_at=10.01, now=10.02, observation_valid=True)
    message = kortex_preview_message(decision)
    return dict(kind="synthetic_fixture_not_real_arm_target",
                target_TCP_translation_m=target[:3, 3].tolist(),
                preview_linear_m_s=decision.linear_m_s.tolist(),
                preview_angular_rad_s=decision.angular_rad_s.tolist(),
                sdk_message_not_sent=MessageToDict(message, preserving_proto_field_name=True))


def screen_saved_run(run_path, bounds, center, margin):
    folder = Path(run_path).resolve()
    if (folder / "pose").is_dir():
        folder /= "pose"
    metadata = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if metadata.get("pose_convention") != "object_to_camera; OpenCV axes; translation in metres":
        raise ValueError("Saved run must explicitly declare the expected pose convention")
    image = (folder / "initial_rgb.png").read_bytes()
    if image[:8] != b"\x89PNG\r\n\x1a\n" or image[12:16] != b"IHDR":
        raise ValueError("Expected initial_rgb.png for the saved color-image size")
    image_size = struct.unpack(">II", image[16:24])
    K = np.loadtxt(folder / "cam_K.txt")
    T_O_P = np.eye(4)
    T_O_P[:3, 3] = center
    paths = sorted((folder / "ob_in_cam").glob("*.txt"), key=lambda path: int(path.stem))
    if not paths:
        raise ValueError("No saved object-to-camera poses found")
    rows, reasons = [], Counter()
    for path in paths:
        try:
            result = camera_geometry(np.loadtxt(path), T_O_P, bounds, K, image_size, margin)
        except ValueError as error:
            result = dict(passed=False, reasons=["invalid_pose_matrix"], error=str(error))
        reasons.update(result["reasons"])
        rows.append(dict(frame=int(path.stem), **result))
    rejected = [row for row in rows if not row["passed"]]
    centers_behind = [row for row in rows if "center_behind_camera" in row["reasons"]]
    return dict(
        kind="camera_geometry_only_not_closed_loop_replay", pose_directory=str(folder),
        bounds_O_m=np.asarray(bounds).tolist(), part_center_O_m=list(center),
        image_size=list(image_size), image_margin_px=margin,
        poses=len(rows), geometric_passes=len(rows) - len(rejected), rejected=len(rejected),
        rejection_reason_counts=dict(reasons),
        first_rejected_frame=rejected[0]["frame"] if rejected else None,
        first_center_behind_frame=centers_behind[0]["frame"] if centers_behind else None,
        every_behind_center_rejected=all(not row["passed"] for row in centers_behind),
        limitations=[
            "Passing geometry is not proof of correct tracking, pose accuracy or absence of occlusion.",
            "No synchronized arm pose was recorded; no real base-frame targets are reconstructed.",
            "This does not replay source freshness, depth residuals or robot dynamics.",
            "First rejection is not the ground-truth first frame of tracking loss.",
        ], frames=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-run", type=Path, help="Saved run or its pose/ subfolder")
    parser.add_argument("--bounds-m", nargs=6, type=float, metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"))
    parser.add_argument("--part-center-m", nargs=3, type=float)
    parser.add_argument("--margin-px", type=float, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.pose_run and (args.bounds_m is None or args.part_center_m is None):
        parser.error("Saved-run screening requires explicit --bounds-m and --part-center-m for that CAD model")
    report = dict(mode="offline_only", motion_commands_sent=0, robot_connection_opened=False,
                  validated_for_motion=False, dependencies={
                      name: version(name) for name in ("numpy", "scipy", "kortex-api")},
                  sources=verify_sources(), preview_limits=asdict(PreviewLimits()),
                  synthetic_example=synthetic_preview())
    if args.pose_run:
        report["saved_run"] = screen_saved_run(args.pose_run, np.array(args.bounds_m).reshape(2, 3),
                                               args.part_center_m, args.margin_px)
    output = args.output or (Path(__file__).resolve().parents[1] / "upstream" / "debug" /
                             f"gen3-follow-preview-{time.time_ns()}")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Offline follow check complete. No robot connection or motion commands.")
    if "saved_run" in report:
        saved = report["saved_run"]
        print(f"Saved poses: {saved['poses']}; geometry rejected: {saved['rejected']}")
        print(f"Rejection reasons (may overlap): {saved['rejection_reason_counts']}")
    print(f"Report: {path.resolve()}")


if __name__ == "__main__":
    main()
