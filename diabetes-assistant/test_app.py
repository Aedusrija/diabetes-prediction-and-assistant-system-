print("Test file is running...")

from flask import Flask

app = Flask(__name__)

@app.route("/")
def home():
    return "<h2>Flask is working!</h2>"

if __name__ == "__main__":
    print("Starting Flask...")
    app.run(debug=True)
