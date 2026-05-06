def read_file(file):
    content = file.read().decode("utf-8", errors="ignore")
    return content