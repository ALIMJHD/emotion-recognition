import os
import kagglehub

def download_fer2013():
    os.makedirs("~/.kaggle", exist_ok=True)
    os.system("mv kaggle.json ~/.kaggle/")
    os.system("chmod 600 ~/.kaggle/kaggle.json")

    dataset_path = kagglehub.dataset_download("msambare/fer2013")
    print("✅ Downloaded dataset to:", dataset_path)
    return dataset_path
