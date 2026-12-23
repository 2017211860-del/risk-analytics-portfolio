"""Optional browser smoke test. Uses a temporary database, not the user's experiments."""
import tempfile
import threading
import time
from pathlib import Path

import uvicorn
from playwright.sync_api import sync_playwright

import app


def exercise(page):
    page.set_default_timeout(12000)
    page.goto((app.ROOT / "index.html").as_uri())
    page.get_by_text("请从本地服务打开工作台").wait_for()
    assert page.locator("#plan").is_hidden()
    assert page.locator("#startup a").get_attribute("href") == "http://127.0.0.1:8765/"
    assert not page.locator("#error").inner_text()

    page.route("**/api/analyze", lambda route: route.abort(), times=1)
    page.goto("http://127.0.0.1:18765/")
    for user in app.storage.ROLES:
        page.locator("#new-"+user).fill("test-only-"+user)
    page.get_by_text("创建账号并进入登录页").click()

    def sign_in(user):
        page.select_option("#account", user)
        page.locator("#password").fill("test-only-"+user)
        page.get_by_role("button", name="登录", exact=True).click()
        page.locator("#logout").wait_for()

    sign_in("admin")
    page.locator("#csv").set_input_files(app.SOURCE)
    page.locator("#until").fill("2026-10-01")
    page.get_by_text("校验并冻结", exact=True).click()
    page.get_by_text("该文件已导入", exact=False).wait_for()
    page.locator("#logout").click()
    sign_in("analyst")
    page.get_by_text("无法连接 RiskPilot", exact=False).wait_for()
    assert "start.cmd" in page.locator("#error").inner_text()
    assert not page.locator("#view").inner_text()
    page.get_by_role("button", name="重新分析").click()
    page.get_by_text("冻结 S2 并验证 5 月").wait_for()
    assert not page.locator("#error").inner_text()
    page.locator(".pick button").click()
    page.locator("dialog[open]").wait_for()
    assert page.locator("dialog tbody tr").count() == 40
    page.get_by_text("关闭", exact=True).click()
    page.locator("#floor").fill("69")
    page.get_by_role("button", name="重新分析").click()
    page.get_by_text("0 / 17 可推荐", exact=True).wait_for()
    page.get_by_text("恢复默认").click()
    page.get_by_text("冻结 S2 并验证 5 月").click()
    page.get_by_text("请使用策略复核人账号登录", exact=False).wait_for()
    assert page.locator("#reason").count() == 0
    page.locator("#logout").click()
    sign_in("reviewer")
    page.locator("#reason").fill("已核对模拟样本")
    page.get_by_text("批准影子对照").click()
    page.get_by_text("查看 8 月表现").click()
    page.get_by_text("超限复查", exact=True).wait_for()
    assert "26 / 660" in page.locator("#stage").inner_text()
    page.get_by_text("暂停影子对照").click()
    page.get_by_text("已暂停", exact=True).wait_for()
    for width in (1366, 390):
        page.set_viewport_size({"width": width, "height": 900})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.locator("#logout").click()
    sign_in("auditor")
    page.get_by_text("APPROVE", exact=True).wait_for()
    assert page.locator("#editor").is_hidden()
    assert page.locator("#upload").is_hidden()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        app.DB = Path(tmp) / "smoke.sqlite3"
        server = uvicorn.Server(uvicorn.Config(app.app, host="127.0.0.1", port=18765,
                                               log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(.05)
            assert server.started
            browser = pw.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            exercise(page)
            assert not errors, errors
            browser.close()
            print("Edge smoke test passed")
        finally:
            server.should_exit = True
            thread.join(5)
