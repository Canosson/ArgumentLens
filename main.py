import subprocess

if __name__ == "__main__":
    subprocess.run(
        ["streamlit", "run", "app/streamlit_app.py"],
        check=True,
    )
