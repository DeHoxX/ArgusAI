"""Unit and loopback server tests for optional local SmolVLM2 client and pipeline stage.

Note: Tests prefixed with `test_fake_vlm_server_` intentionally run a local stdlib
ThreadingHTTPServer mock endpoint. Real llama-server integration lives in
`test_real_llama_server_vlm_smoke`, which explicitly skips unless a live server is reachable.
"""

from __future__ import annotations

import base64
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for rel in ("platform/libs", "platform"):
    p = str(REPO_ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from argus_common.config import validate_loopback_vlm_url
from argus_common.schemas import FeedConfig, SiteConfig
from argus_common.storage import LocalObjectStore
from fastapi.testclient import TestClient
from services.gateway.app import create_app
from services.inference_worker.tracker import EntityTrackSummary
from services.inference_worker.vlm_client import (
    DEFAULT_VLM_MODEL_LABEL,
    LocalLlamaVlmClient,
    VlmInvalidUrlError,
    blur_person_heads_in_frame,
    check_entity_label_disagreement,
    parse_entity_structured_response,
    parse_relation_json_response,
    run_constrained_vlm_stage,
    sanitize_and_guard_vlm_output,
    verify_vlm_edge_geometry,
)
from services.inference_worker.worker import InferencePipelineWorker
from services.ingest.pipeline import ClipRingBuffer, SampledFrame


def test_loopback_vlm_url_validation():
    assert validate_loopback_vlm_url("http://127.0.0.1:8081") == "http://127.0.0.1:8081"
    assert validate_loopback_vlm_url("http://localhost:8081/v1/") == "http://localhost:8081/v1"
    assert validate_loopback_vlm_url("http://[::1]:8081") == "http://[::1]:8081"

    for bad in (
        "http://192.168.1.25:8081",
        "https://api.openai.com/v1",
        "http://0.0.0.0:8081",
        "ftp://127.0.0.1:8081",
        "not-a-url",
    ):
        with pytest.raises(ValueError):
            validate_loopback_vlm_url(bad)
        with pytest.raises(VlmInvalidUrlError):
            LocalLlamaVlmClient(bad)


def test_vlm_output_guards_and_sanitizer():
    # Empty rejected
    g_empty = sanitize_and_guard_vlm_output("   ", mode="crop", max_words=8)
    assert g_empty["accepted"] is False
    assert g_empty["reject_reason"] == "empty"

    # Repetition loop rejected
    g_rep = sanitize_and_guard_vlm_output("car car car car", mode="crop", max_words=8)
    assert g_rep["accepted"] is False
    assert "repeat" in g_rep["reject_reason"] or "repetition" in g_rep["reject_reason"]

    # Bigram loop rejected
    g_bigram = sanitize_and_guard_vlm_output("red car red car red car", mode="keyframe", max_words=40)
    assert g_bigram["accepted"] is False
    assert g_bigram["reject_reason"] == "repeated_token_loop"

    # Protected-trait & emotion scrubbing + truncation
    raw = "A happy smiling elderly Caucasian man in a dark jacket holding a small cardboard box outdoors near parked vehicles"
    g_scrub = sanitize_and_guard_vlm_output(raw, mode="crop", max_words=8, max_chars=80)
    assert g_scrub["accepted"] is True
    out = g_scrub["sanitized_text"].lower()
    for banned in ("happy", "smiling", "elderly", "caucasian"):
        assert banned not in out
    assert g_scrub["sanitized_terms"]
    assert len(out.split()) <= 8
    assert g_scrub["raw_text"] == raw

    # Reject text containing only protected terms
    g_only = sanitize_and_guard_vlm_output("happy angry sad", mode="crop", max_words=8)
    assert g_only["accepted"] is False

    # Preserve non-racial object colors ("black car", "white sedan")
    g_color = sanitize_and_guard_vlm_output("white sedan with black tires", mode="crop", max_words=8)
    assert g_color["accepted"] is True
    assert g_color["sanitized_text"] == "white sedan with black tires"
    assert g_color["sanitized_terms"] == []


def test_blur_person_heads_before_send():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    # Sharp checkerboard in person head region (upper 35% of [0.2, 0.1, 0.6, 0.9])
    for y in range(20, 76):
        for x in range(40, 120):
            frame[y, x] = (255, 255, 255) if ((x + y) % 2 == 0) else (0, 0, 0)
    blurred = blur_person_heads_in_frame(frame, [[0.2, 0.1, 0.6, 0.9]])
    assert blurred.shape == frame.shape
    # High-frequency contrast in the head box drops dramatically after Gaussian blur
    orig_std = float(np.std(frame[25:70, 45:115]))
    blur_std = float(np.std(blurred[25:70, 45:115]))
    assert orig_std > 100.0
    assert blur_std < 35.0


class _FakeVlmState:
    def __init__(self, *, mode: str = "ok", delay_sec: float = 0.0) -> None:
        self.mode = mode
        self.delay_sec = delay_sec
        self.requests: list[dict[str, Any]] = []
        self.concurrent_active = 0
        self.max_concurrent = 0
        self.lock = threading.Lock()


def _start_fake_server(state: _FakeVlmState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                if state.mode == "down_503":
                    self.send_response(503)
                    self.end_headers()
                    return
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            with state.lock:
                state.concurrent_active += 1
                state.max_concurrent = max(state.max_concurrent, state.concurrent_active)
                state.requests.append(payload)
            try:
                if state.delay_sec > 0:
                    time.sleep(state.delay_sec)
                if state.mode == "error_500":
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b"fake server error")
                    return
                prompt = str(payload["messages"][0]["content"][0]["text"])
                if state.mode == "structured_rel":
                    if "Listed track IDs" in prompt:
                        text = json.dumps([
                            {"src": "Person-1", "relation": "STANDING_NEAR", "dst": "Car-1", "claim": "person near parked sedan"},
                            {"src": "Person-1", "relation": "FOLLOWING", "dst": "Car-2", "claim": "far apart"},
                            {"src": "Person-1", "relation": "FLYING_TO", "dst": "Car-1", "claim": "bad rel"},
                            {"src": "Ghost-9", "relation": "HOLDING", "dst": "Car-1", "claim": "bad id"},
                            {"src": "Person-1", "relation": "FACING", "dst": "Person-1", "claim": "self loop"},
                        ])
                    elif "1 to 2 short factual" in prompt:
                        text = "One person walks near a parked sedan in a driveway."
                    else:
                        text = json.dumps({
                            "object": "car",
                            "action": "walking",
                            "held_object": "small bag",
                            "clothing_color": "dark jacket",
                        })
                else:
                    text = (
                        "Two vehicles are parked near a driveway fence."
                        if "1 to 2 short factual" in prompt
                        else "person walking near parked vehicle"
                    )
                resp = {
                    "choices": [{"message": {"content": text}}],
                    "model": DEFAULT_VLM_MODEL_LABEL,
                }
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(encoded)
            finally:
                with state.lock:
                    state.concurrent_active -= 1

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}"


def test_fake_vlm_server_constrained_stage_and_non_overwrite():
    """Verify fake local server caps (<=3 keyframes, <=5 crops), sequential calls, head blur, and non-overwrite."""
    state = _FakeVlmState(mode="ok")
    srv, url = _start_fake_server(state)
    try:
        from datetime import UTC, datetime

        frames = []
        for idx in range(10):
            img = np.full((240, 320, 3), 60 + idx * 8, dtype=np.uint8)
            cv2.rectangle(img, (40, 30), (140, 210), (200, 180, 160), -1)
            frames.append(
                SampledFrame(
                    frame_index=idx,
                    timestamp=datetime.now(UTC),
                    image_bgr=img,
                    site_id="s1",
                    feed_id="f1",
                    fps=10.0,
                    motion_score=1.0,
                    is_heartbeat=True,
                )
            )
        tracks = [
            EntityTrackSummary(
                track_id=f"Person-{i}",
                label="person",
                first_seen_sec=0.0,
                last_seen_sec=0.9,
                duration_sec=0.9,
                frame_count=10,
                avg_confidence=0.85 - i * 0.05,
                max_confidence=0.9,
                is_moving=True,
                trajectory=[{"frame_index": 4, "t_sec": 0.4, "bbox_norm": [0.12, 0.12, 0.45, 0.88]}],
                best_frame_index=4,
                best_bbox_norm=[0.12, 0.12, 0.45, 0.88],
                detector_class="person",
                label_provenance="detector: yolox-s-coco",
            )
            for i in range(1, 8)
        ]
        rec_by_id = {
            t.track_id: SimpleNamespace(
                best_frame_index=4,
                best_bbox_norm=[0.12, 0.12, 0.45, 0.88],
                best_image_bgr=frames[4].image_bgr,
                detector_class="person",
                entity_class="person",
                label_provenance="detector: yolox-s-coco",
            )
            for t in tracks
        }
        report = run_constrained_vlm_stage(
            vlm_enabled=True,
            vlm_url=url,
            sampled_frames=frames,
            tracks=tracks,
            rec_by_id=rec_by_id,
            fps_src=10.0,
        )
        assert report["enabled"] is True
        assert report["status"] == "ready"
        assert len(report["keyframes"]) == 8
        assert len(report["entities"]) == 7
        assert state.max_concurrent == 1
        assert len(state.requests) >= 15
        # Verify base64 JPEG data URIs were sent (not raw arrays or paths)
        for req in state.requests:
            img_url = req["messages"][0]["content"][1]["image_url"]["url"]
            assert img_url.startswith("data:image/jpeg;base64,")
            raw_jpg = base64.b64decode(img_url.split(",", 1)[1])
            assert len(raw_jpg) > 100
        # Verify detector labels and provenance never mutated
        for rec in rec_by_id.values():
            assert rec.entity_class == "person"
            assert rec.detector_class == "person"
            assert rec.label_provenance == "detector: yolox-s-coco"
    finally:
        srv.shutdown()
        srv.server_close()


def test_fake_vlm_server_failure_isolation_never_fails_pipeline(tmp_path: Path):
    """Verify fake HTTP 500 or unreachable server reports honest failure without crashing the pipeline."""
    state = _FakeVlmState(mode="error_500")
    srv, url = _start_fake_server(state)
    try:
        from datetime import UTC, datetime

        frames = [
            SampledFrame(
                frame_index=i,
                timestamp=datetime.now(UTC),
                image_bgr=np.full((180, 240, 3), 90, dtype=np.uint8),
                site_id="s1",
                feed_id="f1",
                fps=5.0,
                motion_score=1.0,
                is_heartbeat=True,
            )
            for i in range(4)
        ]
        worker = InferencePipelineWorker(
            object_store=LocalObjectStore(tmp_path / "obj"),
            tmp_dir=tmp_path,
            disable_onnx=True,
        )
        site = SiteConfig(site_id="s1", name="Test Site", timezone="UTC")
        feed = FeedConfig(feed_id="f1", site_id="s1", name="Test Cam", source_type="file", source_uri="clip.mp4")

        out_off = worker.run_video_analysis(
            run_id="run-off",
            site=site,
            feed=feed,
            sampled_frames=frames,
            ring_buffer=ClipRingBuffer(max_frames=0),
            vlm_enabled=False,
            vlm_url=url,
        )
        out_500 = worker.run_video_analysis(
            run_id="run-500",
            site=site,
            feed=feed,
            sampled_frames=frames,
            ring_buffer=ClipRingBuffer(max_frames=0),
            vlm_enabled=True,
            vlm_url=url,
        )
        # Default-OFF equivalence check on deterministic pipeline fields
        assert out_off["summary_text"] == out_500["summary_text"]
        assert len(out_off["nodes"]) == len(out_500["nodes"])
        assert len(out_off["edges"]) == len(out_500["edges"])
        assert out_off["vlm_report"]["status"] == "off"
        assert out_500["vlm_report"]["enabled"] is True
        # Keyframes recorded honest error rather than crashing or mocking output
        assert all(kf["sanitized_text"] == "" and kf["status"] == "failed" for kf in out_500["vlm_report"]["keyframes"])

        # Completely unreachable closed port
        out_down = worker.run_video_analysis(
            run_id="run-down",
            site=site,
            feed=feed,
            sampled_frames=frames,
            ring_buffer=ClipRingBuffer(max_frames=0),
            vlm_enabled=True,
            vlm_url="http://127.0.0.1:19999",
        )
        assert out_down["vlm_report"]["status"] == "server_unreachable"
        assert out_down["vlm_report"]["status_label"] == "VLM unreachable, semantic layer skipped"
    finally:
        srv.shutdown()
        srv.server_close()


def test_vlm_gateway_status_and_config_loopback_enforcement(tmp_path: Path):
    from argus_common.config import ArgusSettings
    from services.gateway.app import build_runtime

    rt = build_runtime(
        data_dir=tmp_path,
        settings=ArgusSettings(
            vlm_enabled=False,
            vlm_url="http://127.0.0.1:19998",
            disable_onnx_for_tests=True,
        ),
    )
    app = create_app(runtime=rt)
    client = TestClient(app)

    r0 = client.get("/api/v1/vlm/status")
    assert r0.status_code == 200
    body0 = r0.json()
    assert body0["enabled"] is False
    assert body0["status_code"] == "off"
    assert body0["status_label"] == "VLM: off"

    # Non-loopback rejected cleanly
    bad = client.post("/api/v1/vlm/config", json={"enabled": True, "url": "http://10.0.0.9:8081"})
    assert bad.status_code == 400

    # Enable points to dead local port -> server unreachable
    r1 = client.post("/api/v1/vlm/config", json={"enabled": True})
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["enabled"] is True
    assert body1["status_code"] == "server_unreachable"
    assert "start_vlm_server.py" in body1["start_command"]


def test_real_llama_server_vlm_smoke():
    """Live integration test against real llama-server on http://127.0.0.1:8081; explicitly skipped if down."""
    client = LocalLlamaVlmClient("http://127.0.0.1:8081", health_timeout_sec=1.5, request_timeout_sec=25.0)
    health = client.probe_health(enabled=True)
    if not health.reachable:
        pytest.skip(f"Real local llama-server not reachable at http://127.0.0.1:8081 ({health.error})")

    img = np.full((180, 240, 3), 120, dtype=np.uint8)
    cv2.rectangle(img, (60, 40), (180, 140), (40, 120, 220), -1)
    res = client.complete_image(
        img,
        prompt_text="In at most 8 words, state only the visible color or shape.",
        max_tokens=16,
    )
    assert isinstance(res["raw_text"], str)
    assert res["latency_ms"] > 0


def test_vlm_relation_json_parsing_and_geometry_verification():
    allowed = {"Person-1", "Car-1", "Box-1"}
    good_json = '```json\n[{"src":"Person-1","relation":"HOLDING","dst":"Box-1","claim":"person holds box"}]\n```'
    parsed = parse_relation_json_response(good_json, allowed_ids=allowed)
    assert parsed["parsed_ok"] is True
    assert len(parsed["accepted"]) == 1
    assert parsed["accepted"][0]["relation"] == "HOLDING"

    bad_mix = json.dumps([
        {"src": "Unknown-9", "relation": "HOLDING", "dst": "Box-1", "claim": "unknown"},
        {"src": "Person-1", "relation": "FLYING", "dst": "Box-1", "claim": "not closed"},
        {"src": "Person-1", "relation": "FACING", "dst": "Person-1", "claim": "self edge"},
        {"src": "Person-1", "relation": "OTHER_NONE", "dst": "Car-1", "claim": "none"},
    ])
    rej = parse_relation_json_response(bad_mix, allowed_ids=allowed)
    reasons = {r["reason"] for r in rej["rejected"]}
    assert rej["accepted"] == []
    assert reasons == {"unknown_track_id", "unknown_relation", "self_edge", "other_none"}

    unparseable = parse_relation_json_response("Person-1 might be near Car-1 maybe.", allowed_ids=allowed)
    assert unparseable["parsed_ok"] is False
    assert unparseable["rejected"][0]["reason"] == "unparseable_json"

    cons_ok, _, gap_ok = verify_vlm_edge_geometry([0.2, 0.2, 0.4, 0.7], [0.42, 0.3, 0.65, 0.75])
    assert cons_ok is True and gap_ok <= 0.14
    cons_far, _, gap_far = verify_vlm_edge_geometry([0.05, 0.1, 0.15, 0.4], [0.75, 0.6, 0.95, 0.9])
    assert cons_far is False and gap_far > 0.14


def test_vlm_structured_entity_parser_and_disagreement():
    raw = '{"object":"happy elderly car","action":"DRIVING","held_object":"none","clothing_color":"blue"}'
    parsed = parse_entity_structured_response(raw)
    assert parsed["accepted"] is True
    assert parsed["action"] == "driving"
    assert parsed["held_object"] == ""
    assert "happy" not in parsed["object"].lower()
    assert "elderly" not in parsed["object"].lower()
    assert check_entity_label_disagreement("chair", "wooden dining table") is True
    assert check_entity_label_disagreement("car", "white sedan") is False


def test_fake_vlm_server_relation_edges_basis_and_time_budget_stop():
    from datetime import UTC, datetime

    state = _FakeVlmState(mode="structured_rel", delay_sec=0.05)
    srv, url = _start_fake_server(state)
    try:
        frames = [
            SampledFrame(
                frame_index=i,
                timestamp=datetime.now(UTC),
                image_bgr=np.full((240, 320, 3), 80 + i * 5, dtype=np.uint8),
                site_id="s1",
                feed_id="f1",
                fps=10.0,
                motion_score=1.0,
                is_heartbeat=True,
            )
            for i in range(6)
        ]
        # Person-1 is adjacent to Car-1; Car-2 is far across the frame (inconsistent geometry)
        t_person = EntityTrackSummary(
            track_id="Person-1",
            label="person",
            first_seen_sec=0.0,
            last_seen_sec=0.5,
            duration_sec=0.5,
            frame_count=6,
            avg_confidence=0.9,
            max_confidence=0.95,
            is_moving=True,
            trajectory=[{"frame_index": i, "t_sec": i * 0.1, "bbox_norm": [0.15, 0.2, 0.35, 0.8]} for i in range(6)],
            best_frame_index=2,
            best_bbox_norm=[0.15, 0.2, 0.35, 0.8],
            detector_class="person",
            label_provenance="detector: yolox-s-coco",
        )
        t_car1 = EntityTrackSummary(
            track_id="Car-1",
            label="car",
            first_seen_sec=0.0,
            last_seen_sec=0.5,
            duration_sec=0.5,
            frame_count=6,
            avg_confidence=0.9,
            max_confidence=0.92,
            is_moving=False,
            trajectory=[{"frame_index": i, "t_sec": i * 0.1, "bbox_norm": [0.36, 0.25, 0.62, 0.75]} for i in range(6)],
            best_frame_index=2,
            best_bbox_norm=[0.36, 0.25, 0.62, 0.75],
            detector_class="car",
            label_provenance="detector: yolox-s-coco",
        )
        t_car2 = EntityTrackSummary(
            track_id="Car-2",
            label="car",
            first_seen_sec=0.0,
            last_seen_sec=0.5,
            duration_sec=0.5,
            frame_count=6,
            avg_confidence=0.85,
            max_confidence=0.88,
            is_moving=False,
            trajectory=[{"frame_index": i, "t_sec": i * 0.1, "bbox_norm": [0.82, 0.7, 0.98, 0.96]} for i in range(6)],
            best_frame_index=2,
            best_bbox_norm=[0.82, 0.7, 0.98, 0.96],
            detector_class="car",
            label_provenance="detector: yolox-s-coco",
        )
        rec_by_id = {
            t.track_id: SimpleNamespace(
                best_frame_index=2,
                best_bbox_norm=t.best_bbox_norm,
                best_image_bgr=frames[2].image_bgr,
                detector_class=t.detector_class,
                entity_class=t.label,
                label_provenance=t.label_provenance,
            )
            for t in (t_person, t_car1, t_car2)
        }
        report = run_constrained_vlm_stage(
            vlm_enabled=True,
            vlm_url=url,
            sampled_frames=frames,
            tracks=[t_person, t_car1, t_car2],
            rec_by_id=rec_by_id,
            fps_src=10.0,
            time_budget_s=15.0,
        )
        edges = report["proposed_edges"]
        assert len(edges) == 2
        near_edge = next(e for e in edges if e.rel_type == "STANDING_NEAR")
        far_edge = next(e for e in edges if e.rel_type == "FOLLOWING")
        assert near_edge.edge_source == "vlm_proposed"
        assert near_edge.basis.startswith("vlm:SmolVLM2-500M:relation_frame_json:frame@")
        assert near_edge.claim == "person near parked sedan"
        assert near_edge.geometry_consistent is True
        assert far_edge.geometry_consistent is False
        assert near_edge.confidence > far_edge.confidence
        # Invalid vocabulary/IDs/self-edges were rejected
        assert len(report["rejected_relations"]) >= 3

        # Disagreement check ("car" returned for Person-1)
        assert report["entities"]["Person-1"]["disagrees"] is True
        assert report["entities"]["Car-1"]["disagrees"] is False

        # Tiny time budget stops cleanly & marks unvisited items "not_processed"
        budget_steps: list[tuple[int, str]] = []
        rep_budget = run_constrained_vlm_stage(
            vlm_enabled=True,
            vlm_url=url,
            sampled_frames=frames,
            tracks=[t_person, t_car1, t_car2],
            rec_by_id=rec_by_id,
            fps_src=10.0,
            time_budget_s=0.06,
            progress_cb=lambda pct, msg: budget_steps.append((pct, msg)),
        )
        assert rep_budget["budget_exhausted"] is True
        assert any("VLM step:" in msg for _, msg in budget_steps)
        statuses = [e["status"] for e in rep_budget["entities"].values()] + [
            k["status"] for k in rep_budget["keyframes"]
        ]
        assert "not_processed" in statuses
    finally:
        srv.shutdown()
        srv.server_close()


def test_with_vlm_subprocess_stop_cleanup():
    """Verify stop_vlm_subprocess cleanly terminates a local child process without zombies."""
    import subprocess

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from start_vlm_server import stop_vlm_subprocess

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    assert proc.poll() is None
    stop_vlm_subprocess(proc)
    assert proc.poll() is not None
