from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
import time
import pandas as pd

def get_all_article_urls():
    """
    Step 1: Collect all article URLs from paginated listing
    """
    print("="*60)
    print("STEP 1: Collecting article URLs from all pages")
    print("="*60)
    
    # Setup Chrome in headless mode (optional - runs in background)
    # chrome_options = Options()
    # chrome_options.add_argument("--headless")
    # driver = webdriver.Chrome(options=chrome_options)
    
    driver = webdriver.Chrome()  # Visible browser
    
    all_urls = set()  # Use set to avoid duplicates
    page_num = 1
    
    try:
        while True:
            if page_num == 1:
                url = "https://www.anylogic.com/resources/articles/"
            else:
                url = f"https://www.anylogic.com/resources/articles/?PAGEN_1={page_num}"
            
            print(f"\nLoading page {page_num}: {url}")
            driver.get(url)
            time.sleep(3)  # Wait for page to load
            
            # Find article links
            article_links = driver.find_elements(By.CSS_SELECTOR, "div.block-papers__article-col h2 a")
            
            if not article_links:
                print(f"No articles found on page {page_num}. Stopping.")
                break
            
            # Extract URLs
            page_urls = []
            for link in article_links:
                article_url = link.get_attribute('href')
                if article_url:
                    all_urls.add(article_url)
                    page_urls.append(article_url)
            
            print(f"  → Found {len(page_urls)} articles on this page")
            print(f"  → Total unique articles so far: {len(all_urls)}")
            
            # Check if there's a next page
            # Look for pagination or "next" button
            # If the page returns empty or same content, stop
            if len(page_urls) == 0:
                break
            
            page_num += 1
            
            # Safety limit
            if page_num > 50:  # Adjust if needed
                print("Reached page limit (50). Stopping.")
                break
        
        print(f"\n{'='*60}")
        print(f"✓ Collected {len(all_urls)} unique article URLs")
        print(f"{'='*60}\n")
        
        return list(all_urls)
    
    finally:
        driver.quit()

def scrape_article_metadata(driver, url):
    """
    Step 2: Extract metadata from individual article page
    """
    try:
        driver.get(url)
        time.sleep(2)
        
        # Extract title
        title_elem = driver.find_element(By.CSS_SELECTOR, "h1[itemprop='name headline']")
        title = title_elem.text.strip()
        
        # Extract metadata tags
        industry = None
        application_area = None
        method = None
        
        meta_links = driver.find_elements(By.CSS_SELECTOR, "ul.block-papers__article-meta a")
        
        for link in meta_links:
            href = link.get_attribute('href')
            text = link.text.strip()
            
            if 'type=industry' in href:
                industry = text
            elif 'type=application_area' in href:
                application_area = text
            elif 'type=simulation_method' in href:
                method = text
        
        return {
            'url': url,
            'title': title,
            'industry': industry,
            'application_area': application_area,
            'method': method
        }
    
    except Exception as e:
        print(f"    Error: {e}")
        return {
            'url': url,
            'title': None,
            'industry': None,
            'application_area': None,
            'method': None,
            'error': str(e)
        }

def scrape_all_articles(article_urls):
    """
    Step 3: Scrape metadata from all article pages
    """
    print("="*60)
    print("STEP 2: Scraping metadata from individual articles")
    print("="*60)
    
    driver = webdriver.Chrome()
    articles = []
    total = len(article_urls)
    
    try:
        for idx, url in enumerate(article_urls, 1):
            print(f"[{idx}/{total}] Scraping: {url}")
            
            article_data = scrape_article_metadata(driver, url)
            articles.append(article_data)
            
            time.sleep(1.5)  # Be polite to the server
            
            # Save progress every 25 articles
            if idx % 25 == 0:
                temp_df = pd.DataFrame(articles)
                temp_df.to_csv(f'anylogic_progress_{idx}.csv', index=False)
                print(f"  ✓ Progress saved: {idx} articles")
        
        # Save final dataset
        df = pd.DataFrame(articles)
        df.to_csv('anylogic_articles.csv', index=False)
        
        print(f"\n{'='*60}")
        print(f"✓ SUCCESS! Scraped {len(df)} articles")
        print(f"✓ Saved to anylogic_articles.csv")
        print(f"{'='*60}")
        
        # Statistics
        print(f"\n=== Dataset Statistics ===")
        print(f"Total articles: {len(df)}")
        print(f"With industry: {df['industry'].notna().sum()}")
        print(f"With application_area: {df['application_area'].notna().sum()}")
        print(f"With method: {df['method'].notna().sum()}")
        
        return df
    
    finally:
        driver.quit()

# Main execution
if __name__ == "__main__":
    print("\n🚀 Starting AnyLogic scraper...\n")
    
    # Step 1: Get all article URLs
    article_urls = get_all_article_urls()
    
    # Save URLs to file
    with open('article_urls.txt', 'w') as f:
        for url in article_urls:
            f.write(url + '\n')
    print(f"✓ Saved URLs to article_urls.txt\n")
    
    # Step 2: Scrape each article
    df = scrape_all_articles(article_urls)
    
    # Display results
    print("\n=== Label Distributions ===")
    print("\nIndustry:")
    print(df['industry'].value_counts())
    print("\nApplication Area:")
    print(df['application_area'].value_counts())
    print("\nMethod:")
    print(df['method'].value_counts())
    
    print("\n=== Sample Data ===")
    print(df.head(3))
    
    print("\n✨ All done! Ready for Semantic Scholar enrichment.")