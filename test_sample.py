import time

def test_response_time():
    start = time.time()
    
    response = requests.get("http://127.0.0.1:5000/")
    
    end = time.time()

    assert (end - start) < 2   # must respond within 2 sec