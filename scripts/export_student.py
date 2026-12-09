"""Lightning ckpt -> backbone-only state_dict (loadable via build_student(name).model.load_state_dict)."""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = {k[len("student.model."):]: v for k, v in ck["state_dict"].items() if k.startswith("student.model.")}
    assert sd, "no student.model.* keys found"
    torch.save({"state_dict": sd, "student": ck["hyper_parameters"]["student"]}, a.out)
    print(f"saved {len(sd)} tensors for {ck['hyper_parameters']['student']} -> {a.out}")


if __name__ == "__main__":
    main()
