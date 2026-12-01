def fetch(url):
    try:
        return call(url, timeout=5)
    except TimeoutError:
        return retry(url)
