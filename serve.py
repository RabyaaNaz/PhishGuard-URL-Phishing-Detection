from app import app

if __name__ == "__main__":
    # Runs the website on this computer only, without the debug restart feature.
    app.run(host="127.0.0.1", port=5000, debug=False)