"""Compatibility entry point for the shared BoxUAV JAX server."""

# Keep the original frame decoder import available to evaluation scripts.
if __package__:
    from .boxuav_inference import read_frame as read_frame
else:
    from boxuav_inference import read_frame as read_frame


def main():
    if __package__:
        from .serve_boxuav_jax import main as serve
    else:
        from serve_boxuav_jax import main as serve

    serve()


if __name__ == "__main__":
    main()
