"""rigid_denoise_weight and renormalize_after_denoise: the images that the rigid step gets if denoise_rigid=True.

All comparisons are exact: the same operations on the same 8 bit images must give the same pixels.
"""

import pickle

import numpy as np
import pytest
from skimage import exposure, io, restoration

from valis import preprocessing, registration, serial_rigid, warp_tools

from . import synthetic

RIGID_DENOISE_WEIGHT = 0.05
# The settings of our script, and the defaults of VALIS
SCRIPT_SETTINGS = {"crop_for_rigid_reg": False, "create_masks": False}
VALIS_SETTINGS = {}


def denoise_for_rigid(registrar):
    """The oracle: body of denoise_for_rigid in our run_valis.py (lines 349-355 at commit 4d87601), copied verbatim.
    The script puts it in the place of Valis.denoise_images."""
    unsmoothed = {name: slide.processed_img for name, slide in registrar.slide_dict.items()}
    for slide in registrar.slide_dict.values():
        smoothed = restoration.denoise_tv_chambolle(slide.processed_img, weight=RIGID_DENOISE_WEIGHT)
        warp_tools.save_img(slide.processed_img_f, exposure.rescale_intensity(smoothed, out_range="uint8"))
    registrar.normalize_images()                 # reads processed_img_f, sets processed_img
    for name, slide in registrar.slide_dict.items():
        slide.processed_img = unsmoothed[name]


@pytest.fixture(scope="module")
def register(tmp_path_factory):
    """run(denoise_images=None, **kwargs): rigid registration of the synthetic pair, with denoise_images in the place
    of the method of Valis if given. Returns the registrar, the images that the rigid step read, and the processed
    images in memory after register(), both as {slide name: image}."""
    src = tmp_path_factory.mktemp("denoise_pair")
    ref_f, _ = synthetic.write_deformed_pair(src, synthetic.deformation())
    generate = serial_rigid.SerialRigidRegistrar.generate_img_obj_list

    def run(denoise_images=None, **kwargs):
        read = {}

        def recorded_generate(self, *args, **kw):
            generate(self, *args, **kw)
            read.update({img_obj.name: img_obj.image.copy() for img_obj in self.img_obj_list})

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(serial_rigid.SerialRigidRegistrar, "generate_img_obj_list", recorded_generate)
            if denoise_images is not None:
                mp.setattr(registration.Valis, "denoise_images", denoise_images)
            registrar = registration.Valis(str(src), str(tmp_path_factory.mktemp("denoise")), reference_img_f=str(ref_f),
                                           align_to_reference=True, max_processed_image_dim_px=512,
                                           non_rigid_registrar_cls=None, **kwargs)
            rigid, _, _ = registrar.register()
        assert rigid is not None  # register() catches its own errors
        assert sorted(read) == ["moving", "ref"]
        return registrar, read, {name: slide.processed_img for name, slide in registrar.slide_dict.items()}
    return run


@pytest.fixture(scope="module")
def processed(register):
    """The processed images of a run without denoising (VALIS_SETTINGS)."""
    _, read, in_memory = register(denoise_rigid=False)
    _assert_same(read, in_memory)
    return in_memory


def _assert_same(got, expected):
    assert got.keys() == expected.keys()
    differ = {name: int((got[name] != expected[name]).sum()) if got[name].shape == expected[name].shape else "shape"
              for name in got if not np.array_equal(got[name], expected[name])}
    assert not differ, f"px that differ: {differ}"


def _assert_all_differ(a, b):
    assert not [name for name in a if np.array_equal(a[name], b[name])]


def _smoothed(registrar, processed, weight):
    """weight None: the one VALIS estimates, noise / 400."""
    smoothed = {}
    for name, img in processed.items():
        mask = registrar.crop_rigid_reg_mask(registrar.get_slide(name))
        w = restoration.estimate_sigma(img[mask != 0]) / 400 if weight is None else weight
        smoothed[name] = exposure.rescale_intensity(restoration.denoise_tv_chambolle(img, weight=w), out_range="uint8")
    return smoothed


def _normalized(registrar, imgs):
    """Joint normalisation with norm_method "img_stats", the default."""
    masks = [registrar.crop_rigid_reg_mask(registrar.get_slide(name)) for name in imgs]
    _, stats = preprocessing.collect_img_stats(list(imgs.values()), mask_list=masks)
    return {name: exposure.rescale_intensity(preprocessing.norm_img_stats(img, stats), out_range=(0, 255)).astype(np.uint8)
            for name, img in imgs.items()}


@pytest.mark.parametrize("settings", [SCRIPT_SETTINGS, VALIS_SETTINGS], ids=["script settings", "VALIS settings"])
def test_same_images_as_our_script(register, settings):
    _, plain, _ = register(denoise_rigid=False, **settings)
    _, script_read, script_in_memory = register(denoise_for_rigid, denoise_rigid=True, **settings)
    _assert_all_differ(script_read, plain)  # the oracle does something

    _, read, in_memory = register(denoise_rigid=True, rigid_denoise_weight=RIGID_DENOISE_WEIGHT,
                                  renormalize_after_denoise=True, **settings)
    _assert_same(read, script_read)
    _assert_same(in_memory, script_in_memory)
    _assert_same(in_memory, plain)


@pytest.mark.parametrize(("weight", "renormalize"), [(RIGID_DENOISE_WEIGHT, False), (None, True)])
def test_each_parameter_alone(register, processed, weight, renormalize):
    registrar, read, in_memory = register(denoise_rigid=True, rigid_denoise_weight=weight,
                                          renormalize_after_denoise=renormalize)
    expected = _smoothed(registrar, processed, weight)
    _assert_same(read, _normalized(registrar, expected) if renormalize else expected)
    _assert_same(in_memory, processed)


def test_defaults_denoise_as_before(register, processed):
    """Regression guard, passes on the code without the parameters: noise / 400 as the weight, no normalisation."""
    registrar, read, in_memory = register(denoise_rigid=True)
    _assert_all_differ(read, processed)
    _assert_same(read, _smoothed(registrar, processed, weight=None))
    _assert_same(in_memory, processed)


def test_nothing_is_denoised_without_denoise_rigid(register, processed):
    _, read, in_memory = register(denoise_rigid=False, rigid_denoise_weight=RIGID_DENOISE_WEIGHT,
                                  renormalize_after_denoise=True)
    _assert_same(read, processed)
    _assert_same(in_memory, processed)


def test_registrar_pickled_before_the_parameters(register, processed):
    registrar, read, _ = register(denoise_rigid=True)
    for name in ("max_rigid_canvas_px", "rigid_denoise_weight", "renormalize_after_denoise"):
        del registrar.__dict__[name]
    old = pickle.loads(pickle.dumps(registrar))
    old.denoise_images()
    _assert_same({name: io.imread(slide.processed_img_f) for name, slide in old.slide_dict.items()}, read)
    _assert_same({name: slide.processed_img for name, slide in old.slide_dict.items()}, processed)
