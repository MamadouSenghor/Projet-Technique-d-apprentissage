import json

def return_json_content(json_path):
    """
    Reads and returns the content of a JSON file.

    Parameters:
        json_path (str): The path to the JSON file.

    Returns:
        dict: The content of the JSON file as a Python dictionary.
        None: If the file cannot be read or parsed.
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as file:
            content = json.load(file)
        return content
    except FileNotFoundError:
        print(f"Error: The file at '{json_path}' was not found.")
        return None
    except json.JSONDecodeError as e:
        print(f"Error: Failed to decode JSON. {e}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None

import pickle

def load_model(pkl_file_path):
    """
    Loads a machine learning model or object from a .pkl file.

    Parameters:
        pkl_file_path (str): Path to the .pkl file.

    Returns:
        object: The loaded Python object (e.g., ML model).
    """
    try:
        with open(pkl_file_path, 'rb') as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        print(f"Error: File not found at {pkl_file_path}")
        return None
    except Exception as e:
        print(f"An error occurred while loading the file: {e}")
        return None

