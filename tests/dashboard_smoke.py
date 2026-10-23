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
        expect(page.locator('#connection')).to_have_text('Connected')
        expect(page.locator('#active-agent')).to_have_text('Random agent')
        expect(page.locator('#episode-seed')).to_have_text('1000100000')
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
        page.locator('#show-fields').uncheck()
        expect(page.locator('.odor-field').first).to_be_hidden()
        page.locator('#show-fields').check()
        page.locator('[data-agent=odor_rule]').click()
        expect(page.locator('#active-agent')).to_have_text('Odor rule')
        expect(page.locator('#episode-seed')).to_have_text('1000100000')
        page.locator('#seed').fill('-1')
        page.locator('#load').click()
        expect(page.locator('#error')).to_be_visible()
        page.locator('#seed').fill('100')
        page.locator('[data-agent=informed_rule]').click()
        expect(page.locator('#active-agent')).to_have_text('Informed rule')
        expect(page.locator('#error')).to_be_hidden()
        page.locator('#next').click()
        expect(page.locator('#episode-seed')).to_have_text('1000100001')
        page.locator('#episode').fill('0')
        page.locator('#load').click()
        expect(page.locator('#episode-seed')).to_have_text('1000100000')
        page.locator('#timeline').fill('12')
        expect(page.locator('#metric-step')).to_have_text('12 / 200')
        # The desktop workspace fits one screen, as in the original dashboard.
        assert page.evaluate('document.documentElement.scrollHeight <= innerHeight + 1')
        if args.screenshots:
            images.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(images / 'dashboard-simulation.png'), full_page=True)
        page.locator('#results-open').click()
        expect(page.locator('#results-dialog')).to_be_visible()
        expect(page.locator('#results-table tr')).to_have_count(11)
        expect(page.locator('#results-table tr').first).to_contain_text('97.0%')
        sampled = page.locator('#results-table tr').first.inner_text()
        if args.screenshots:
            page.screenshot(path=str(images / 'dashboard-results.png'), full_page=True)
        page.locator('#result-policy').select_option('ppo')
        assert sampled != page.locator('#results-table tr').first.inner_text()
        page.get_by_role('button', name='Close results', exact=True).click()
        page.locator('#environment-open').click()
        expect(page.locator('#environment-details')).to_contain_text('Step limit')
        page.keyboard.press('Escape')
        expect(page.locator('#environment-dialog')).to_be_hidden()
        for width in (390, 768, 1024):
            page.set_viewport_size({'width': width, 'height': 844})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), f'Overflow at {width}px'
            expect(page.locator('#arena')).to_be_visible()
            for side in ('left', 'right'):
                heading = page.locator(f'#{side}-heading').bounding_box()
                bars = page.locator(f'#{side}-receptors').bounding_box()
                assert heading['y'] + heading['height'] <= bars['y'] + 1
                assert abs(heading['x'] - bars['x']) < 2
            page.locator('#results-open').click()
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            page.keyboard.press('Escape')
            if width == 390 and args.screenshots:
                page.screenshot(path=str(images / 'dashboard-mobile.png'), full_page=True)
        assert not errors, errors
        browser.close()
    print('Browser checks passed.')


if __name__ == '__main__':
    main()
