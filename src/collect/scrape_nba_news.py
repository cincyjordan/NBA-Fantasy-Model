from playwright.sync_api import sync_playwright
import csv

OUTPUT_FILE = "data/external/nba_injuries_2018_2023_2.csv"

START_DATE = "2022-03-05"
END_DATE = "2023-10-23"


def scrape():
    rows = []

    with sync_playwright() as p:
        # CONNECT TO YOUR REAL CHROME
        browser = p.chromium.connect_over_cdp("http://localhost:9222")
        context = browser.contexts[0]
        page = context.pages[0]

        print("Using your real Chrome session...")

        # Fill dates
        page.fill('input[name="BeginDate"]', START_DATE)
        page.fill('input[name="EndDate"]', END_DATE)

        # Click injury checkboxes
        labels = page.locator("label")
        for i in range(labels.count()):
            text = labels.nth(i).inner_text().lower()
            if "injured list" in text or "missed games" in text:
                labels.nth(i).click()

        # Submit form
        page.locator('input[type="submit"]').click()
        page.wait_for_timeout(5000)

        while True:
            table = page.locator("table")
            if table.count() == 0:
                break

            trs = table.nth(0).locator("tr")
            # Skip header row (i=0)
            for i in range(1, trs.count()):
                tds = trs.nth(i).locator("td")

                # Some rows may have missing cells, pad with empty strings
                cols = [tds.nth(j).inner_text().strip() if j < tds.count() else "" for j in range(5)]

                # Unpack into meaningful variables
                date, team, acquired, relinquished, notes = cols

                rows.append([date, team, acquired, relinquished, notes])

            # Go to next page if available
            next_link = page.locator('a:has-text("Next")')
            if next_link.count() == 0:
                break

            next_link.click()
            page.wait_for_timeout(6000)

    return rows


def main():
    data = scrape()

    print("Rows:", len(data))

    # Write CSV with proper 5-column header
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", "Team", "Acquired", "Relinquished", "Notes"])
        writer.writerows(data)


if __name__ == "__main__":
    main()
