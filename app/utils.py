import undetected_chromedriver as uc
from selenium.webdriver.remote.remote_connection import RemoteConnection
from bs4 import BeautifulSoup
import time

def scrape_with_selenium(url):

    # Start browser (undetected)
    options = uc.ChromeOptions()             
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--start-maximized")
    RemoteConnection.set_timeout(300)
    driver = uc.Chrome(options=options)
    
    
    try:
        
        print(f"Opening page: {url}")
        driver.get(url)
        time.sleep(4)
        html = driver.page_source
        driver.quit()
        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        
    except Exception as e:
        
        print(f"Error scraping {url}: {e}")
        text = None
        
    return text

def scrape_multiple_urls(url_list):

    results = {}

    for url in url_list:
        print(f"Scraping: {url}")

        try:
            
            options = uc.ChromeOptions()
            options.add_argument("--disable-blink-features=AutomationControlled")
            options.add_argument("--start-maximized")
            
            
            driver = uc.Chrome(options=options)
            driver.set_page_load_timeout(300)
            driver.set_script_timeout(300)
            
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

    
