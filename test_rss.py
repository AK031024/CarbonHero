import urllib.request
import xml.etree.ElementTree as ET
import re

url = 'https://news.google.com/rss/search?q=environment+climate&hl=en-US&gl=US&ceid=US:en'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req) as response:
    xml_data = response.read()

root = ET.fromstring(xml_data)
for item in root.findall('.//item')[:5]:
    title = item.find('title').text
    description = item.find('description').text
    description = re.sub('<[^<]+>', '', description)
    source = item.find('source').text if item.find('source') is not None else "Google News"
    pubdate = item.find('pubDate').text
    print(f"[{pubdate}] {title} ({source})")
