from _env_s16b import configure

if __name__=="__main__":
    configure()
    from comor_v2.stage16b.cli import main
    main("aggregate")
