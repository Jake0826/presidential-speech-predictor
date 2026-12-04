import os
import csv
import requests
from bs4 import BeautifulSoup


def get_last_page_key(url):
    r = requests.get(url)
    soup = BeautifulSoup(r.content, "html5lib")
    c = soup.find("li", attrs={"class": "pager-last"})
    if c and c.a and "href" in c.a.attrs:
        last_link = str(c.a["href"])
        number = last_link[last_link.find("=") + 1:]
        return int(number)
    return 0


def get_documents(page_url):
    last_key = get_last_page_key(page_url)
    speech_pages = []
    for index in range(last_key + 1):
        print(f"  Scraping page {index}...")
        complete_url = page_url + f"?page={index}"
        r = requests.get(complete_url)
        soup = BeautifulSoup(r.content, "html5lib")
        table = soup.find("section", attrs={
                          "id": "block-views-related-documents-block-1"})
        if not table:
            continue
        table = table.find_all("span", attrs={"class": "field-content"})
        for elem in table:
            if elem.a and "href" in elem.a.attrs:
                speech_pages.append(
                    "https://www.presidency.ucsb.edu" + elem.a["href"])
    return speech_pages


def main():
    relevant_urls = [
        ("trump_2nd_term", "https://www.presidency.ucsb.edu/people/president/donald-j-trump-2nd-term"),
        ("trump_1st_term", "https://www.presidency.ucsb.edu/people/president/donald-j-trump-1st-term"),
        ("obama", "https://www.presidency.ucsb.edu/people/president/barack-obama"),
        ("w-bush", "https://www.presidency.ucsb.edu/people/president/george-w-bush"),
        ("clinton", "https://www.presidency.ucsb.edu/people/president/william-j-clinton"),
        ("hw-bush", "https://www.presidency.ucsb.edu/people/president/george-bush"),
        ("reagan", "https://www.presidency.ucsb.edu/people/president/ronald-reagan"),
        ("carter", "https://www.presidency.ucsb.edu/people/president/jimmy-carter"),
        ("ford", "https://www.presidency.ucsb.edu/people/president/gerald-r-ford"),
        ("nixon", "https://www.presidency.ucsb.edu/people/president/richard-nixon"),
        ("johnson", "https://www.presidency.ucsb.edu/people/president/lyndon-b-johnson"),
        ("kennedy", "https://www.presidency.ucsb.edu/people/president/john-f-kennedy"),
        ("eisenhower", "https://www.presidency.ucsb.edu/people/president/dwight-d-eisenhower"),
    ]
    directory = "presidential_speech_links"
    os.makedirs(directory, exist_ok=True)
    for key, url in relevant_urls:
        print(f"Processing {key}...")
        speeches_lst = get_documents(url)
        filename = os.path.join(directory, f"{key}_speeches.csv")
        with open(filename, "w", newline="") as file:
            writer = csv.writer(file)
            for speech in speeches_lst:
                writer.writerow([speech])
        print(f"  Saved {len(speeches_lst)} speeches to {filename}")


if __name__ == "__main__":
    main()
