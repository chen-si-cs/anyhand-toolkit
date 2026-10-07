# Use from the main AnyHand model repository

The toolkit is an ordinary Python dependency, not a submodule or a copy of the
model repository. Locally, install it into the model's existing environment:

```bash
python -m pip install -e /path/to/anyhand-toolkit
```

Once `chen-si-cs/anyhand-toolkit` is published, pin an actual release tag or
commit in the model's optional data-access requirements, for example:

```text
anyhand-toolkit @ git+https://github.com/chen-si-cs/anyhand-toolkit.git@ACTUAL_RELEASE_TAG
```

Replace the placeholder with an existing tag; this repository has not assumed
that GitHub publication has happened. The toolkit is unnecessary for existing
model code that already has a compatible WebDataset loader. It adds inspection,
downloads, metric depth, and visual examples without changing that loader.

Suggested main-repo README section, after the toolkit has been published:

```markdown
## Dataset access

For downloading, inspecting, and visualizing the original AnyHand dataset,
see [AnyHand Toolkit](https://github.com/chen-si-cs/anyhand-toolkit).
It includes a lightweight TAR reader, checksummed downloads, and a notebook
showing RGB, depth, 2D keypoints, and interactive camera-space 3D keypoints.
Model training and inference instructions remain in this repository.
```

