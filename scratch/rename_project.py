import os

def replace_in_file(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        new_content = content.replace('alora', 'alora')
        new_content = new_content.replace('alora', 'alora')
        new_content = new_content.replace('Alora', 'Alora')
        new_content = new_content.replace('Alora', 'Alora')
        
        if new_content != content:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            print(f"Updated: {file_path}")
    except (UnicodeDecodeError, PermissionError):
        pass

def main():
    root_dir = '/home/shrey/Alora'
    exclude_dirs = {'.git', '.pytest_cache', '__pycache__', 'alora.egg-info'}
    
    for root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in dirs if d not in exclude_dirs]
        for file in files:
            if file.endswith(('.py', '.md', '.toml', '.yaml', '.json', '.txt', '.html')):
                replace_in_file(os.path.join(root, file))

if __name__ == "__main__":
    main()
