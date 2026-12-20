"""Exercise the packaged offline application where a local Chrome browser is available."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from cognitive.analysis import demo_recordings, write_report

_MAC = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
_CHROME = (
    shutil.which("google-chrome")
    or shutil.which("chromium")
    or (str(_MAC) if _MAC.is_file() else None)
)


@pytest.mark.skipif(not _CHROME, reason="Chrome or Chromium needed to execute the offline UI")
def test_report_browser(tmp_path):
    """Use an isolated browser profile. The data and application run entirely on disk."""
    runs = demo_recordings()
    # Rounding and re-parsing the largest finite axis labels can give Infinity.
    runs["Continuous tracking"].actions[0] = [sys.float_info.max, -sys.float_info.max]
    report = write_report(runs, tmp_path / "demo.html")
    assertions = """
<script>
const results = [];
for (const [i, button] of document.querySelectorAll("nav button").entries()) {
    button.click();
    for (const tab of document.querySelectorAll("#views button")) {
        tab.click();
        const lines = document.querySelectorAll("#graph path").length;
        if (!lines || /undefined|NaN|Infinity/.test(document.body.innerText)) throw Error("chart");
        document.querySelector("#next").click();
        if (document.querySelector("#time").textContent !== "t = 1") throw Error("step");
        document.querySelector("#back").click();
    }
    document.querySelector("#jump").click();
    const count = document.querySelectorAll("#views button").length;
    results.push([i, count, +document.querySelector("#step").value]);
}
document.title = JSON.stringify(results);
</script>
"""
    original = report.read_text(encoding="utf-8")
    report.write_text(original.replace("</body>", assertions + "</body>"), encoding="utf-8")
    output = subprocess.run(
        [
            _CHROME,
            "--headless",
            "--no-first-run",
            "--disable-background-networking",
            "--disable-component-update",
            f"--user-data-dir={tmp_path / 'profile'}",
            "--dump-dom",
            report.as_uri(),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    results = json.loads(output.stdout.split("<title>")[1].split("</title>")[0])
    assert [row[:2] for row in results] == [[0, 3], [1, 3], [2, 4], [3, 3]]
    assert results[1][2] == 32
