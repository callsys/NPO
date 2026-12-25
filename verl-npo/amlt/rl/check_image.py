"""Fail unless every image an AMLT YAML can run is one of the approved base images.

The YAML is parsed, so text inside a description or a comment cannot satisfy the check,
and a flow mapping, a duplicate key or a nested ``environment`` cannot hide another image.
"""

import sys

import yaml

ALLOWED = {
    ("YOUR_REGISTRY.azurecr.io", "YOUR_NAMESPACE/nvpt_2602_v9:safe"),
}


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate mapping keys instead of silently keeping the last one."""

    def construct_mapping(self, node, deep=False):
        """Build a mapping after checking that no key repeats."""
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if key in seen:
                raise ValueError(f"duplicate key {key!r} at line {key_node.start_mark.line + 1}")
            seen.add(key)
        return super().construct_mapping(node, deep)


def image_settings(node, path="$"):
    """Yield every mapping that names an image or a registry, wherever it is nested."""
    if isinstance(node, dict):
        if "image" in node or "registry" in node:
            yield path, node.get("registry"), node.get("image")
        for key, value in node.items():
            yield from image_settings(value, f"{path}.{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from image_settings(value, f"{path}[{index}]")


def check(path):
    """Return the problems found in one YAML file."""
    try:
        with open(path) as stream:
            document = yaml.load(stream, Loader=UniqueKeyLoader)
    except (OSError, ValueError, yaml.YAMLError) as error:
        return [f"cannot parse: {error}"]
    if not isinstance(document, dict) or not isinstance(document.get("environment"), dict):
        return ["no top-level environment mapping"]
    found = list(image_settings(document))
    if "$.environment" not in [where for where, _, _ in found]:
        return ["environment does not set registry and image"]
    return [
        f"{where}: {registry}/{image} is not approved"
        for where, registry, image in found
        if (registry, image) not in ALLOWED
    ]


def main(paths):
    """Check every given file; exit non-zero when any image is not approved."""
    if not paths:
        print("usage: check_image.py <amlt-yaml> [...]", file=sys.stderr)
        return 2
    failed = False
    for path in paths:
        for problem in check(path):
            print(f"Image not approved in {path}: {problem}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
