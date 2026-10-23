"""Check the running dashboard and optionally refresh its README screenshots."""
import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--screenshots', action='store_true')
    parser.add_argument('--browser-path')
    args = parser.parse_args()
    images = Path(__file__).resolve().parents[1] / 'docs' / 'images'
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.browser_path)
        page = browser.new_page(viewport={'width': 1440, 'height': 900})
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(args.url)
        expect(page.locator('#episode-status')).to_have_text('Paused')
        expect(page.locator('[data-agent=random]')).to_have_attribute('aria-pressed', 'true')
        page.locator('#step').click()
        expect(page.locator('#metric-step')).to_have_text('1 / 200')
        page.locator('#restart').click()
        expect(page.locator('#metric-step')).to_have_text('0 / 200')
        page.locator('#play').click()
        expect(page.locator('#episode-status')).to_have_text('Running')
        expect(page.locator('#metric-step')).not_to_have_text('0 / 200')
        page.locator('#play').click()
        expect(page.locator('#episode-status')).to_have_text('Paused')
        page.locator('#timeline').fill('4')
        expect(page.locator('#metric-step')).to_have_text('4 / 200')
        for agent in ('odor_rule', 'informed_rule'):
            with page.expect_response(lambda r: '/api/replay?' in r.url) as response:
                page.locator(f'[data-agent={agent}]').click()
            assert response.value.ok
            expect(page.locator(f'[data-agent={agent}]')).to_have_attribute('aria-pressed', 'true')
            expect(page.locator('#play')).to_be_enabled()
        with page.expect_response(lambda r: '/api/replay?' in r.url) as response:
            page.locator('#next').click()
        assert response.value.json()['episode'] == 1
        expect(page.locator('#play')).to_be_enabled()
        page.locator('#timeline').fill('12')
        expect(page.locator('#metric-step')).to_have_text('12 / 200')
        data = response.value.json()
        frame = data['frames'][12]
        expect(page.locator('#metric-reward')).to_have_text(f"{frame['total_reward']:.2f}")
        half = len(frame['observation']) // 2
        expect(page.locator('#odor-left')).to_have_text(f"{sum(frame['observation'][:half]):.3f}")
        expect(page.locator('#odor-right')).to_have_text(f"{sum(frame['observation'][half:]):.3f}")
        # The desktop workspace fits one screen, as in the original dashboard.
        assert page.evaluate('document.documentElement.scrollHeight <= innerHeight + 1')
        if args.screenshots:
            images.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(images / 'dashboard-simulation.png'), full_page=True)
        for width in (390, 768, 1024):
            page.set_viewport_size({'width': width, 'height': 844})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), f'Overflow at {width}px'
            expect(page.locator('#arena')).to_be_visible()
            if width == 390 and args.screenshots:
                page.screenshot(path=str(images / 'dashboard-mobile.png'), full_page=True)
        assert not errors, errors
        browser.close()
    print('Browser checks passed.')


if __name__ == '__main__':
    main()
