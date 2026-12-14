"""Tests of the collection of the quiz answers (no network, no real data)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import quiz_answers as qa  # noqa: E402

HEAD = ("received_utc,submission_id,record_type,quiz_version,annotator,background,years_fd,acknowledge,panel_id,"
        "label_start_h,label_end_h_excl,panel_status,panel_comment,event_no,onset_h,minimum_h,depth_auto_pct,"
        "confidence,tags,note,exported_utc")


def _rows(t, sid, who, status, events=0):
    base = f"{t},{sid},{{}},v9,{who},expert,3,yes,P01,96,600,{status},"
    out = [base.format("panel") + ",,,,,,,,2026-11-23 10:00"]
    out += [base.format("event") + f",{k + 1},120,150,-3.1,sure,slow,\"a, b\",2026-11-23 10:00" for k in range(events)]
    return out


def test_last_submission_of_each_annotator_counts():
    text = "\n".join([HEAD] + _rows("2026-11-23T10:00:00.000Z", "s1", "Ann Lee", "no_fd")
                     + _rows("2026-11-23T11:00:00.000Z", "s2", "ann  lee ", "fd_marked", events=2)
                     + _rows("2026-11-23T09:00:00.000Z", "s3", "Bob", "not_checked"))
    df = qa.read_collector_csv(text)
    last = qa.latest_submissions(df)
    assert set(last["submission_id"]) == {"s2", "s3"}
    assert (last.loc[last["record_type"] == "event", "note"] == "a, b").all()
    s = qa.summary(df).set_index("submissions")
    assert s.loc[2, "fd_marked"] == 2 and s.loc[2, "panels_checked"] == 1 and s.loc[1, "panels_checked"] == 0


def test_manual_csv_and_collector_mix(tmp_path):
    head = HEAD.split(",", 2)[2]
    f = tmp_path / "radem_fd_labels_Bob_v9.csv"
    f.write_text("﻿" + "\n".join([head, "panel,v9,Bob,expert,3,yes,P01,96,600,no_fd,,,,,,,,,2026-11-23 12:00"]),
                 encoding="utf-8")
    manual = qa.read_manual_csv([f])
    assert manual["submission_id"].iloc[0] == "file:" + f.name
    online = qa.read_collector_csv("\n".join([HEAD] + _rows("2026-11-23T09:00:00.000Z", "s3", "Bob", "not_checked")))
    last = qa.latest_submissions(pd.concat([online, manual], ignore_index=True))
    assert list(last["submission_id"]) == ["file:" + f.name]  # e-mailed later than the online submission


def test_resend_with_same_id_keeps_only_the_last_send():
    # the page re-sends under the same submission_id: the marks of the old send must not be counted
    text = "\n".join([HEAD] + _rows("2026-11-24T15:00:00.000Z", "s1", "Bea", "fd_marked", events=1)
                     + _rows("2026-12-08T14:00:00.000Z", "s1", "Bea", "fd_marked", events=3))
    last = qa.latest_submissions(qa.read_collector_csv(text))
    assert (last["received_utc"] == "2026-12-08T14:00:00.000Z").all()
    assert (last["record_type"] == "event").sum() == 3


def test_alias_counts_as_the_same_annotator():
    text = "\n".join([HEAD] + _rows("2026-11-27T10:00:00.000Z", "s1", "Olivier", "no_fd")
                     + _rows("2026-12-08T14:00:00.000Z", "s1", "Olivier test 2", "fd_marked", events=2))
    df = qa.read_collector_csv(text)
    last = qa.latest_submissions(df, {"Olivier test 2": "Olivier"})
    assert set(last["annotator"]) == {"Olivier"} and (last["record_type"] == "event").sum() == 2
    assert len(qa.latest_submissions(df)["annotator"].unique()) == 2  # without the alias: two annotators
    assert qa.summary(df, {"Olivier test 2": "Olivier"})["submissions"].tolist() == [2]


def test_collector_error_is_raised():
    try:
        qa.read_collector_csv('{"ok":false,"error":"bad token"}')
    except ValueError as e:
        assert "bad token" in str(e)
    else:
        raise AssertionError("no error")


def test_anonymise_removes_names_and_free_text():
    text = "\n".join([HEAD] + _rows("2026-11-23T10:00:00.000Z", "s1", "Ann Lee", "fd_marked", events=1)
                     + _rows("2026-11-23T11:00:00.000Z", "s2", "Bob", "no_fd")
                     + _rows("2026-11-23T12:00:00.000Z", "s3", "Gaia", "no_fd"))
    last = qa.latest_submissions(qa.read_collector_csv(text))
    anon = qa.anonymise(last, team=["gaia"])
    assert set(anon["annotator"]) == {"expert-A", "expert-B", "team-1"}
    assert not anon.astype(str).apply(lambda c: c.str.contains("Ann|Bob|Gaia")).any().any()
    assert (anon[list(qa.PRIVATE)] == "").all().all()
    assert len(qa.latest_submissions(anon)) == len(anon)
