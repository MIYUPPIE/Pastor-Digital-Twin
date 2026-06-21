import asyncio
import json
import os
from datetime import datetime
from playwright.async_api import async_playwright

USERNAME = "verticalinteractivesolutions@gmail.com"
PASSWORD = "@VerticalCloud10"
DASHBOARD_URL = "https://cloudup.com/dashboard"
OUTPUT_DIR = "cloudup_downloads"
OUTPUT_JSON = "llm_training_data.jsonl"

async def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False) # Keep headful to see what's happening
        page = await browser.new_page()
        
        print("Navigating to login...")
        # Since Cloudup might redirect dashboard to login
        await page.goto(DASHBOARD_URL)
        
        # We need to fill the login form (adjust selectors as needed for Cloudup)
        # Note: Cloudup's actual selectors might differ, you may need to update these.
        try:
            print("Attempting to log in...")
            await page.fill('input[name="user[email]"], input[type="email"]', USERNAME)
            await page.fill('input[name="user[password]"], input[type="password"]', PASSWORD)
            await page.click('button[type="submit"], input[type="submit"]')
            await page.wait_for_load_state('networkidle')
            print("Login submitted.")
        except Exception as e:
            print(f"Could not find standard login fields. Check site manually: {e}")
            
        await page.wait_for_timeout(3000)
        
        # Assuming we are on dashboard now. Find file items.
        # This is a generic approach. Adjust the selector to match Cloudup's actual DOM.
        print("Scanning for files...")
        items = await page.query_selector_all('a.item-link, .stream-item a') 
        
        dataset = []
        for i, item in enumerate(items):
            title = await item.text_content()
            title = title.strip() if title else f"Document_{i}"
            href = await item.get_attribute('href')
            
            # Navigate to item to download or extract text
            if href:
                print(f"Processing {title}...")
                new_page = await browser.new_page()
                try:
                    await new_page.goto(f"https://cloudup.com{href}" if href.startswith('/') else href)
                    await new_page.wait_for_load_state('networkidle')
                    
                    # Extract text content (if it's a viewable text file)
                    # Or download the file. We'll try to extract the main body.
                    content = await new_page.evaluate("document.body.innerText")
                    
                    doc_data = {
                        "title": title,
                        "date": datetime.now().isoformat(),
                        "content": content,
                        "source": href
                    }
                    dataset.append(doc_data)
                    
                    # Write immediately to JSONL
                    with open(OUTPUT_JSON, "a", encoding="utf-8") as f:
                        f.write(json.dumps(doc_data) + "\n")
                        
                except Exception as e:
                    print(f"Failed to process {title}: {e}")
                finally:
                    await new_page.close()
                    
        await browser.close()
        print(f"Done! Saved {len(dataset)} items to {OUTPUT_JSON}")

if __name__ == "__main__":
    asyncio.run(main())
