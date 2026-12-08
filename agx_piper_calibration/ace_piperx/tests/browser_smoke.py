"""Optional Playwright test. Run against an already started local ACE preview."""
import argparse
from playwright.sync_api import sync_playwright

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8794)
    parser.add_argument('--chromium', help='Optional path to an installed Chromium-compatible browser')
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=args.chromium,
                                     args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
        try:
            page = browser.new_page(viewport={'width': 1440, 'height': 960})
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(f'http://127.0.0.1:{args.port}/')
            page.get_by_text('拍摄姿态 01 / 24', exact=True).wait_for()
            target = page.get_by_role('slider').first
            target.focus()
            target.press('ArrowRight')
            page.get_by_text('拍摄姿态 02 / 24', exact=True).wait_for()
            target.press('Home')
            page.get_by_text('拍摄姿态 01 / 24', exact=True).wait_for()
            page.get_by_text('障碍盒检查', exact=True).click()
            page.get_by_text('启用虚拟障碍盒', exact=True).click()
            page.get_by_text('负值表示包围盒重叠。',exact=False).wait_for()
            page.get_by_text('启用虚拟障碍盒', exact=True).click()
            assert not errors, errors
        finally:
            browser.close()

if __name__=='__main__':
    main()
