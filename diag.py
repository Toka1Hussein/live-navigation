import requests, pdfplumber, io
url = "https://www.banquemisr.com/-/media/Usage-limits-and-fees/Usage-limits-and-Fees-AR.ashx"
r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
page = pdfplumber.open(io.BytesIO(r.content)).pages[0]
raw = page.extract_text().split("\n")
for line in raw[:6]:
    print(ascii(line))
print([hex(ord(c)) for c in raw[0] if ord(c) > 0xFB00])