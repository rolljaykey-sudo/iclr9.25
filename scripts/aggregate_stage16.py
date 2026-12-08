from _environment_stage16 import configure

if __name__ == "__main__":
    configure()
    from comor_v2.stage16_cli import main
    main("aggregate")
