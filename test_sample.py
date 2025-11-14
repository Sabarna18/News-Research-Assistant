import undetected_chromedriver as uc
from bs4 import BeautifulSoup
import time

def scrape_with_selenium(url):

    # Start browser (undetected)
    options = uc.ChromeOptions()             
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--start-maximized")

    driver = uc.Chrome(options=options)

    print(f"Opening page: {url}")
    driver.get(url)

    # wait for JS + dynamic content
    time.sleep(4)

    html = driver.page_source
    driver.quit()
    

    soup = BeautifulSoup(html, "html.parser")

    # Extract readable text
    text = soup.get_text(separator="\n", strip=True)

    return text

def scrape_multiple_urls(url_list):

    # Create headless, undetected Chrome
    options = uc.ChromeOptions()
    # options.add_argument("--headless=new")
    # options.add_argument("--disable-gpu")
    # options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-blink-features=AutomationControlled")

    driver = uc.Chrome(options=options)

    results = {}

    for url in url_list:
        print(f"Scraping: {url}")

        try:
            driver.get(url)
            time.sleep(3)   # wait for JS to load

            html = driver.page_source
            soup = BeautifulSoup(html, "html.parser")
            text = soup.get_text(separator="\n", strip=True)

            results[url] = text

        except Exception as e:
            print(f"Error scraping {url}: {e}")
            results[url] = None

    driver.quit()
    return results



if __name__ == "__main__":
    url = "https://www.telegraphindia.com/india/bihar-election-results-will-be-out-friday-do-the-numbers-released-in-the-last-minute-hold-clues/cid/2132755"
    scraped_text = scrape_with_selenium(url)

    print("\n--- SCRAPED CONTENT (first 2000 chars) ---\n")
    print(scraped_text[:2000])
    with open ("sample.txt" , "w" , encoding='utf-8') as file:
        file.write(scraped_text)
    
