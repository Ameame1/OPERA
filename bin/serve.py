"""Serve vLLM with a Triton scratch allocator in spawned workers too."""

if __name__ in {"__main__", "__mp_main__"}:
    import torch
    import triton

    def scratch(size, alignment, stream):
        return torch.empty(size, dtype=torch.uint8, device="cuda")

    triton.set_allocator(scratch)

if __name__ == "__main__":
    from vllm.entrypoints.openai import api_server as server

    server.cli_env_setup()
    parser = server.FlexibleArgumentParser(
        description="vLLM OpenAI-Compatible RESTful API server."
    )
    args = server.make_arg_parser(parser).parse_args()
    server.validate_parsed_serve_args(args)
    server.uvloop.run(server.run_server(args))
