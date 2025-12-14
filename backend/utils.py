from selenium.webdriver.remote.remote_connection import RemoteConnection
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException
import time
import pandas as pd

def scrape_multiple_urls(url_list):

    results = {}

    for url in url_list:
        print(f"Scraping: {url}")

        try:
            
            options = webdriver.ChromeOptions()
            options.add_argument('--headless')  # Run in background
            options.add_argument('--no-sandbox')
            options.add_argument('--disable-dev-shm-usage')
            options.add_argument('user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')
            
            driver = webdriver.Chrome(options=options)
            driver.set_page_load_timeout(60)
            driver.implicitly_wait(10)
            
            try:
                driver.get(url)
            except Exception:
                print(f"Page load exceeded timeout, trying to continue...")
                
            
            time.sleep(3)   # wait for JS to load
            html = driver.page_source
            soup = BeautifulSoup(html, "html.parser")
            text = soup.get_text(separator="\n", strip=True)
            results[url] = text
            driver.quit()

        except Exception as e:
            
            print(f"Error scraping {url}: {e}")
            results[url] = None

    
    return results