import sys
import asyncio
import aiohttp
from bs4 import BeautifulSoup
import csv
import os
import pandas as pd
from tqdm import tqdm
import random
import time
import json
from collections import deque

# OPTIMIZED CONFIGURATION
MAX_CONNECTIONS = 10      # Reduced connections to avoid detection
RETRY_ATTEMPTS = 3        # Number of retry attempts for failed requests
MIN_DELAY = 0.5           # Minimum delay between requests in seconds
MAX_DELAY = 1.5           # Maximum delay between requests in seconds
BATCH_SIZE = 200          # Process this many speeches at once
BATCH_PAUSE = 15          # Seconds to pause between batches
CHECKPOINT_INTERVAL = 50  # Save progress every N speeches

# Browser-like headers to avoid detection
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
    'Connection': 'keep-alive',
    'Upgrade-Insecure-Requests': '1',
    'Cache-Control': 'max-age=0',
}

class SpeechScraper:
    def __init__(self, key):
        self.key = key
        self.checkpoint_file = f"checkpoint_{key}.json"
        self.processed_urls = self._load_checkpoint()
        self.processed_count = len(self.processed_urls)
        self.start_time = time.time()
        
    def _load_checkpoint(self):
        """Load previously processed URLs from checkpoint"""
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, 'r') as f:
                    return set(json.load(f))
            except Exception as e:
                print(f"Error loading checkpoint: {e}")
        return set()
    
    def _save_checkpoint(self):
        """Save processed URLs to checkpoint file"""
        with open(self.checkpoint_file, 'w') as f:
            json.dump(list(self.processed_urls), f)
        
    async def get_speech_async(self, url, count, session):
        """Get the speech content asynchronously with retries"""
        # Skip already processed URLs
        if url in self.processed_urls:
            return True
            
        for attempt in range(RETRY_ATTEMPTS):
            try:
                # Random delay between requests to appear more human-like
                await asyncio.sleep(random.uniform(MIN_DELAY, MAX_DELAY))
                
                async with session.get(url, headers=HEADERS) as response:
                    if response.status == 429:  # Too Many Requests
                        print(f"⚠️ Rate limited! Waiting 30 seconds before retry...")
                        await asyncio.sleep(30)  # Wait longer for rate limit
                        continue
                        
                    if response.status != 200:
                        print(f"Error {response.status} for {url}, attempt {attempt+1}")
                        await asyncio.sleep(3)  # Wait before retry
                        continue
                        
                    html = await response.text()
                    soup = BeautifulSoup(html, "html.parser")  # Faster than html5lib

                    # Extract speech details
                    name_elem = soup.find("h3", class_="diet-title")
                    name = name_elem.get_text(strip=True) if name_elem else "Unknown Speaker"
                    
                    title_elem = soup.find("div", class_="field-ds-doc-title")
                    title = title_elem.get_text(strip=True) if title_elem else "Untitled"
                    
                    date_elem = soup.find("div", class_="field-docs-start-date-time")
                    date = date_elem.get_text(strip=True) if date_elem else "Unknown Date"
                    
                    content_elem = soup.find("div", class_="field-docs-content")
                    content = content_elem.get_text(strip=True) if content_elem else "No content available"

                    # Create safe filename
                    safe_name = "".join([c if c.isalnum() or c in [' ', '-'] else '_' for c in name])
                    filename = f"{safe_name}_{count}.txt"

                    # Create the directory if it doesn't exist
                    directory = f"presidential_speech_text/{self.key}/"
                    os.makedirs(directory, exist_ok=True)
                    
                    # Full path for the file
                    file_path = os.path.join(directory, filename)

                    # Save the details into a text file
                    with open(file_path, "w", encoding="utf-8") as file:
                        file.write(f"{date}\n")
                        file.write(f"{title}\n")
                        file.write(f"{name}\n\n")
                        file.write(f"{content}\n")

                    # Mark this URL as processed
                    self.processed_urls.add(url)
                    self.processed_count += 1
                    
                    # Periodically save progress
                    if self.processed_count % CHECKPOINT_INTERVAL == 0:
                        self._save_checkpoint()
                        current_time = time.time()
                        elapsed = current_time - self.start_time
                        rate = self.processed_count / elapsed
                        print(f"Progress: {self.processed_count} speeches processed at {rate:.2f} speeches/second")
                        
                    return True
                    
            except asyncio.TimeoutError:
                print(f"Timeout for {url}, attempt {attempt+1}")
                if attempt < RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(5)  # Wait longer before retry
                    
            except Exception as e:
                print(f"Error processing {url}, attempt {attempt+1}: {str(e)}")
                if attempt < RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(2)  # Wait before retry
        
        print(f"Failed to process {url} after {RETRY_ATTEMPTS} attempts")
        return False
        
    async def process_batch(self, links_batch, start_index, session):
        """Process a batch of speeches"""
        tasks = []
        for i, link in enumerate(links_batch):
            task = asyncio.create_task(
                self.get_speech_async(link, start_index + i, session)
            )
            tasks.append(task)
        
        # Process tasks with a progress bar
        results = []
        for f in tqdm(
            asyncio.as_completed(tasks), 
            total=len(tasks), 
            desc=f"Batch {start_index//BATCH_SIZE + 1}"
        ):
            result = await f
            results.append(result)
        
        # Return success count for this batch
        return sum(1 for r in results if r)
        
    async def process_all_speeches(self, links):
        """Process all speeches in batches with rate limiting"""
        # Create a connection pool with limits
        connector = aiohttp.TCPConnector(limit=MAX_CONNECTIONS, force_close=True)
        
        # Configure timeout - a bit longer to handle slow responses
        timeout = aiohttp.ClientTimeout(total=90)
        
        # Remove already processed links
        links_to_process = [link for link in links if link not in self.processed_urls]
        print(f"Total links: {len(links)}, Already processed: {len(self.processed_urls)}, Remaining: {len(links_to_process)}")
        
        # Process in batches
        total_success = 0
        
        # Setup session
        async with aiohttp.ClientSession(
            connector=connector, 
            timeout=timeout,
            headers=HEADERS
        ) as session:
            for batch_start in range(0, len(links_to_process), BATCH_SIZE):
                batch = links_to_process[batch_start:batch_start + BATCH_SIZE]
                
                print(f"\nProcessing batch {batch_start//BATCH_SIZE + 1}/{(len(links_to_process)-1)//BATCH_SIZE + 1} ({len(batch)} speeches)")
                batch_success = await self.process_batch(batch, batch_start, session)
                total_success += batch_success
                
                # Save checkpoint after each batch
                self._save_checkpoint()
                
                # Pause between batches to avoid rate limiting
                if batch_start + BATCH_SIZE < len(links_to_process):
                    for i in range(BATCH_PAUSE, 0, -1):
                        print(f"Pausing between batches: {i} seconds remaining", end='\r')
                        await asyncio.sleep(1)
                    print(" " * 50, end='\r')  # Clear the line
        
        return total_success + len(self.processed_urls) - self.processed_count

async def main_async(key):
    scraper = SpeechScraper(key)
    start_time = time.time()
    
    # Load the CSV file with speech links
    links_file = f"presidential_speech_links/{key}_speeches.csv"
    if not os.path.exists(links_file):
        print(f"Error: Links file not found: {links_file}")
        return
        
    links_df = pd.read_csv(links_file)
    links = links_df.iloc[:, 0].tolist()
    
    print(f"Processing {len(links)} speeches for {key}...")
    
    # Create output directory
    os.makedirs(f"presidential_speech_text/{key}/", exist_ok=True)
    
    # Process all speeches
    success_count = await scraper.process_all_speeches(links)
    
    # Final save of checkpoint
    scraper._save_checkpoint()
    
    # Print summary
    elapsed = time.time() - start_time
    print(f"\n=== SUMMARY ===")
    print(f"Completed processing {success_count} of {len(links)} speeches in {elapsed:.2f} seconds")
    if success_count > 0:
        print(f"Average time per speech: {elapsed/success_count:.2f} seconds")

async def process_all_presidents(presidents):
    """Process speeches for multiple presidents one after another"""
    for key in presidents:
        print(f"\n{'='*50}")
        print(f"Starting to process speeches for: {key}")
        print(f"{'='*50}\n")
        await main_async(key)

def main():

    presidents = [ 'carter', 'clinton', 'eisenhower', 
        'ford', 'hw-bush', 'johnson', 'kennedy', 
        'nixon', 'reagan', 'w-bush'
    ]
    asyncio.run(process_all_presidents(presidents))


if __name__ == "__main__":
    main()