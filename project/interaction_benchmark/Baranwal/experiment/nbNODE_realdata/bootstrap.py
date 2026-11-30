"""Run the shared nbNODE bootstrap pipeline for the Baranwal adapter."""

from nbNODE import bootstrap as bootstrap_api

from .nbNODE import adapter


def main() -> None:
    bootstrap_api.run_pipeline(adapter)


if __name__ == "__main__":
    main()
