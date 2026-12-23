"""Uses Studio the way a person does, in Google Chrome.

Skipped unless Playwright is installed: ``uv sync --group browser``.
"""

import re
import socket
import subprocess
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from neuroscope.studio.cli import command

pytest.importorskip("playwright")
from playwright.sync_api import Browser, Page, expect, sync_playwright

TIMEOUT = 30_000

# The position in the page of the marker for one neuron, given its (layer, neuron).
FIND_NEURON = """(chart, [layer, neuron]) => {
  const {_fullLayout: at, _fullData: traces} = chart;
  if (!at || !traces) return null;
  const box = chart.getBoundingClientRect();
  for (const t of traces) {
    const i = (t.customdata || []).findIndex(
      d => d && d[0] === layer && d[1] === neuron);
    if (i >= 0) return [
      box.x + at._size.l + at.xaxis.l2p(t.x[i]),
      box.y + at._size.t + at.yaxis.l2p(t.y[i])];
  }
  return null;
}"""


@pytest.fixture(scope="module")
def address(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tmp_path_factory.mktemp("studio") / "log.txt"
    options = [f"--server.port={port}", "--server.headless=true"]
    with log.open("w") as output:
        server = subprocess.Popen(command(options), stdout=output, stderr=output)
    url = f"http://localhost:{port}"
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"{url}/_stcore/health", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail(f"Studio did not start:\n{log.read_text()}")
        yield url
    finally:
        server.terminate()
        server.wait(timeout=10)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as p:
        chrome = p.chromium.launch(channel="chrome")
        yield chrome
        chrome.close()


@pytest.fixture
def page(browser: Browser, address: str) -> Iterator[Page]:
    page = browser.new_page(viewport={"width": 1400, "height": 1000})
    page.set_default_timeout(TIMEOUT)
    expect.set_options(timeout=TIMEOUT)
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(address)
    page.locator(".js-plotly-plot").first.wait_for()
    yield page
    assert page.get_by_test_id("stException").count() == 0
    assert not errors
    page.close()


def go(page: Page, name: str) -> None:
    page.get_by_test_id("stSidebarNav").get_by_role("link", name=name).click()
    page.get_by_role("heading", name=name, exact=True).wait_for()


def press(page: Page, name: str) -> None:
    page.get_by_role("button", name=name, exact=True).click()


def expect_tile(page: Page, label: str, pattern: str) -> None:
    """Wait for a value: pages redraw from the top, so it can be old at first."""
    metric = page.get_by_test_id("stMetric").filter(has_text=label).first
    value = metric.get_by_test_id("stMetricValue")
    expect(value).to_have_text(re.compile(pattern))


def click_neuron(page: Page, layer: int, neuron: int) -> None:
    """Click once the chart is drawn and has stopped moving."""
    chart = page.locator(".js-plotly-plot").first
    before = None
    for _ in range(100):
        place = chart.evaluate(FIND_NEURON, [layer, neuron])
        if place and place == before:
            page.mouse.click(*place)
            return
        before = place
        page.wait_for_timeout(300)
    pytest.fail(f"Layer {layer}, neuron {neuron} was never drawn.")


def train(page: Page) -> None:
    go(page, "Training")
    press(page, "Start")
    page.get_by_text("Completed all epochs").wait_for(timeout=90_000)


def test_dead_neuron_can_be_found_and_explained(page: Page) -> None:
    card = page.get_by_test_id("stVerticalBlock").filter(has_text="Dead neurons").last
    card.get_by_role("button", name="Load").click()
    expect(page.get_by_text("Loaded Dead neurons")).to_be_visible()
    train(page)
    go(page, "Dashboard")
    expect_tile(page, "Flagged neurons", r"^[1-9]\d*$")

    go(page, "Diagnostics")
    expect(page.get_by_text(re.compile("Dead neuron · Layer 0")).first).to_be_visible()

    go(page, "Network Inspector")
    for neuron in (5, 2, 11, 0):
        click_neuron(page, 0, neuron)
        heading = f"Layer 0, neuron {neuron}"
        expect(page.get_by_text(heading).first).to_be_visible()


def test_pause_playback_and_checkpoint(page: Page, tmp_path: Path) -> None:
    go(page, "Training")
    press(page, "Start")
    press(page, "Pause")
    paused = page.get_by_text(re.compile(r"Paused · epoch \d+ of 100")).inner_text()

    go(page, "Dashboard")
    with page.expect_download() as saved:
        press(page, "Save checkpoint")
    path = tmp_path / "run.nscheckpoint"
    saved.value.save_as(path)
    # The first example replaces the run.
    page.get_by_role("button", name="Load", exact=True).first.click()
    expect(page.get_by_text("Ready · epoch 0 of 100")).to_be_visible()
    page.locator("input[type=file]").set_input_files(path)
    press(page, "Open file")
    expect(page.get_by_text("Checkpoint opened")).to_be_visible()
    expect(page.get_by_text(paused)).to_be_visible()

    go(page, "Training")
    press(page, "Resume")
    page.get_by_text("Completed all epochs").wait_for(timeout=90_000)
    go(page, "Playback")
    press(page, "Play")
    press(page, "Pause")
    expect(page.get_by_role("slider")).to_be_visible()


def test_training_on_a_csv_file(page: Page, tmp_path: Path) -> None:
    rows = np.random.default_rng(0).normal(size=(80, 2))
    lines = ["width,<b>length</b>,kind"]
    lines += [f"{a},{b},{'big' if a + b > 0 else 'small'}" for a, b in rows]
    path = tmp_path / "shapes.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    go(page, "Datasets")
    page.get_by_text("Your own CSV file").click()
    page.locator("input[type=file]").set_input_files(path)
    press(page, "Use this data")
    expect(page.get_by_text("Current run: shapes.csv")).to_be_visible()
    train(page)
    expect_tile(page, "Validation accuracy", r"^(100|[89]\d)")
