"""Exercise the demo in a real browser with isolated temporary storage.

python scripts/browser_smoke.py
Requires: pip install -r requirements-dev.txt; playwright install chromium
"""
from pathlib import Path
import sys
import tempfile
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptography.fernet import Fernet
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server
from webapp.app import create_app


def main():
    artifacts = Path(__file__).resolve().parent.parent / 'artifacts'
    artifacts.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        app = create_app({'TESTING': True, 'DATABASE': str(Path(directory)/'browser.sqlite3'),
                          'SECRET_KEY': 'browser-test', 'TOKEN_ENCRYPTION_KEY': Fernet.generate_key(),
                          'BASE_URL': '', 'SPOTIFY_CLIENT_ID': None, 'STRAVA_CLIENT_ID': None,
                          'TEMPORARY_STORAGE': True, 'CONTACT_EMAIL': 'test@example.com'})
        server = make_server('127.0.0.1', 0, app, threaded=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                for name, viewport in [('desktop', {'width': 1440, 'height': 1000}),
                                       ('mobile', {'width': 390, 'height': 844})]:
                    context = browser.new_context(viewport=viewport)
                    page = context.new_page()
                    errors = []
                    page.on('pageerror', lambda error: errors.append(str(error)))
                    page.on('console', lambda msg: errors.append(msg.text) if msg.type == 'error' else None)
                    page.goto(f'http://127.0.0.1:{server.server_port}')
                    route = page.locator('.run-route')
                    assert route.is_visible() and route.evaluate('img => img.naturalWidth > 0')
                    assert page.locator('.planner-intro').bounding_box()['height'] <= 280
                    page.screenshot(path=str(artifacts/f'{name}-home.png'), full_page=True)
                    assert page.get_by_role('button', name='Preview my playlist').is_disabled()
                    assert page.get_by_role('link', name='Connect Spotify').bounding_box()['y'] < viewport['height']
                    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
                    page.get_by_role('link', name='Try the demo').click()
                    page.get_by_label('Run duration').fill('45')
                    page.get_by_role('button', name='Build a sample playlist').click()
                    page.wait_for_url('**/plans/*')
                    assert page.get_by_text('Your soundtrack.', exact=True).is_visible()
                    assert page.locator('.track-list li').count() >= 10
                    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
                    page.locator('#distance_miles').fill('3.2')
                    page.locator('input[name=enjoyment][value="4"]').check()
                    page.locator('input[name=music_fit][value="5"]').check()
                    page.locator('#notes').fill('Loved the calm start. The middle felt right.')
                    page.get_by_role('button', name='Save my check-in').click()
                    page.wait_for_url('**#feedback')
                    assert page.get_by_text('Feedback saved.', exact=False).is_visible()
                    page.screenshot(path=str(artifacts/f'{name}-plan.png'), full_page=True)
                    page.get_by_role('link', name='Run journal', exact=True).click()
                    assert page.get_by_text('3.2 mi · 4/5 enjoyment', exact=False).is_visible()
                    assert not errors, errors
                    context.close()
                    print(f'{name}: plan, feedback, history, layout and JavaScript checks passed')
                browser.close()
        finally:
            server.shutdown()
            thread.join(timeout=5)


if __name__ == '__main__':
    main()
