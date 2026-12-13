"""Optional local configuration file for development runs."""


def load_local_env(path):
    """Supply local defaults while preserving exported environment variables."""
    if not path.is_file():
        raise FileNotFoundError(f"Local environment file not found: {path}")
    try:
        from dotenv import load_dotenv
    except ModuleNotFoundError as error:
        if error.name != "dotenv":
            raise
        raise RuntimeError("Install the local dependencies from requirements-dev.txt to use --env-file.") from error
    load_dotenv(dotenv_path=path, override=False)
