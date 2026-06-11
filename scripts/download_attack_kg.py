"""Download the MITRE ATT&CK Enterprise dataset (STIX 2.0) from mitre/cti."""
import json
import requests

URL = 'https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json'
OUT = 'data/enterprise-attack.json'

if __name__ == '__main__':
    print(f'Downloading {URL} ...')
    response = requests.get(URL, timeout=120)
    response.raise_for_status()
    with open(OUT, 'w') as f:
        json.dump(response.json(), f)
    print(f'Saved -> {OUT}')
