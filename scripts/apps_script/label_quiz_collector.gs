/**
 * Collector of the labelling-quiz answers (scripts/06_label_quiz.py, NOTES §6.3).
 *
 * Google Apps Script bound to a Google Sheet, deployed as a Web app
 * (Deploy > New deployment > Web app; Execute as: Me; Who has access: Anyone).
 * The quiz page POSTs the same rows as its CSV export; the export rows are fetched by
 * scripts/07_fetch_quiz_answers.py. After every change of this file: Deploy > Manage deployments > Edit >
 * Version: New version (the /exec URL stays the same).
 *
 * Script properties (Project settings > Script properties):
 *   SUBMIT_TOKEN  written in the quiz page (config label_quiz.submit_token): it only stops random POSTs
 *   EXPORT_TOKEN  read access for scripts/07_fetch_quiz_answers.py: only in config/local.yaml, never in the page
 *   NOTIFY        optional, comma-separated e-mail addresses that get each submission as a CSV attachment
 *
 * Sheets (created on first use): "answers_<version>" = one row per CSV row, with received_utc and
 * submission_id in front (one sheet per quiz version, so a new column in a new version breaks nothing);
 * "submissions" = one row per POST. Everything is stored as plain text (no formulas from the annotators' notes).
 */
const MAX_ROWS = 5000, MAX_CELL = 2000;

function doPost(e) {
  const lock = LockService.getScriptLock();
  try {
    const props = PropertiesService.getScriptProperties();
    const body = JSON.parse(e.postData.contents);
    if (!body || !props.getProperty("SUBMIT_TOKEN") || body.token !== props.getProperty("SUBMIT_TOKEN"))
      return json_({ok: false, error: "bad token"});
    const rows = body.rows;
    if (!Array.isArray(rows) || rows.length < 2 || rows.length > MAX_ROWS || !Array.isArray(rows[0])
        || rows[0][0] !== "record_type" || !rows.every(r => Array.isArray(r) && r.length === rows[0].length))
      return json_({ok: false, error: "bad rows"});
    const version = safe_(body.quiz_version, 20), sid = safe_(body.submission_id, 64);
    if (!version || !sid) return json_({ok: false, error: "missing version or submission_id"});
    const now = new Date().toISOString();
    const cells = rows.map(r => r.map(v => (v === null || v === undefined) ? "" : String(v).slice(0, MAX_CELL)));

    lock.waitLock(20000);
    const ss = SpreadsheetApp.getActiveSpreadsheet();
    const sh = sheet_(ss, "answers_" + version, ["received_utc", "submission_id"].concat(cells[0]));
    const data = cells.slice(1).map(r => [now, sid].concat(r));
    sh.getRange(sh.getLastRow() + 1, 1, data.length, data[0].length).setNumberFormat("@").setValues(data);
    const log = sheet_(ss, "submissions", ["received_utc", "submission_id", "quiz_version", "annotator",
                                            "panels_checked", "panels", "rows"]);
    const entry = [[now, sid, version, safe_(body.annotator, 100), String(body.n_checked ?? ""),
                    String(body.n_panels ?? ""), String(data.length)]];
    log.getRange(log.getLastRow() + 1, 1, 1, entry[0].length).setNumberFormat("@").setValues(entry);
    SpreadsheetApp.flush();
    lock.releaseLock();

    notify_(props.getProperty("NOTIFY"), version, entry[0], cells);
    return json_({ok: true, received_utc: now, rows: data.length});
  } catch (err) {
    try { lock.releaseLock(); } catch (e2) {}
    return json_({ok: false, error: String(err).slice(0, 200)});
  }
}

/** GET ?version=v1.2&token=EXPORT_TOKEN -> CSV of answers_<version>; without a valid token only a ping. */
function doGet(e) {
  const p = (e && e.parameter) || {};
  const token = PropertiesService.getScriptProperties().getProperty("EXPORT_TOKEN");
  if (!token || p.token !== token) return json_({ok: true, service: "radem-fd quiz collector"});
  const sh = SpreadsheetApp.getActiveSpreadsheet().getSheetByName("answers_" + safe_(p.version, 20));
  if (!sh) return json_({ok: false, error: "no answers for this version"});
  const csv = sh.getDataRange().getDisplayValues().map(r => r.map(csvCell_).join(",")).join("\n");
  return ContentService.createTextOutput(csv).setMimeType(ContentService.MimeType.CSV);
}

function notify_(to, version, entry, cells) {
  if (!to) return;
  const who = entry[3] || "anonymous";
  const csv = "﻿" + cells.map(r => r.map(csvCell_).join(",")).join("\n");
  const name = `radem_fd_labels_${who.replace(/[^A-Za-z0-9_-]+/g, "_")}_${version}.csv`;
  try {
    MailApp.sendEmail({to: to, subject: `[RADEM quiz ${version}] answers from ${who} (${entry[4]}/${entry[5]} panels)`,
                       body: `Submission ${entry[1]} received ${entry[0]}: ${entry[6]} rows, saved in sheet answers_${version}.`,
                       attachments: [Utilities.newBlob(csv, "text/csv", name)]});
  } catch (err) { /* the answers are already in the sheet: a failed e-mail must not fail the submission */ }
}

function sheet_(ss, name, header) {
  let sh = ss.getSheetByName(name);
  if (!sh) {
    sh = ss.insertSheet(name);
    sh.getRange(1, 1, 1, header.length).setNumberFormat("@").setValues([header]);
    sh.setFrozenRows(1);
  }
  return sh;
}

function safe_(v, n) { return String(v ?? "").replace(/[^A-Za-z0-9 ._@-]+/g, "_").slice(0, n); }
function csvCell_(v) { const s = String(v ?? ""); return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; }
function json_(o) { return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON); }

/** Run by hand from the editor (Run > deleteTestRows): deletes the rows of annotator "TEST" in all answers_* sheets
 *  and in "submissions", and the sheet answers_test. Use it after testing a new quiz version. */
function deleteTestRows() {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  const t = ss.getSheetByName("answers_test");
  if (t) ss.deleteSheet(t);
  ss.getSheets().filter(sh => sh.getName().startsWith("answers_") || sh.getName() === "submissions").forEach(sh => {
    const v = sh.getDataRange().getValues(), col = v[0].indexOf("annotator");
    if (col < 0) return;
    for (let i = v.length - 1; i >= 1; i--) if (String(v[i][col]).trim().toUpperCase() === "TEST") sh.deleteRow(i + 1);
  });
}
