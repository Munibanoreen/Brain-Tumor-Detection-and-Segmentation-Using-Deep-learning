from .attention import CBAM, ECA, RoPEAttention2D, SEBlock
from .student import AEKDLightStudent
from .teacher import MobileNetV2Teacher, RegNetYTeacher

TEACHERS = {
    # proposed teacher: RegNetY-8GF + SE + RoPE + ECA
    "regnety_aekd": lambda nc, **kw: RegNetYTeacher(nc, **kw),
    # RegNetY without the extra attention (for comparison)
    "regnety_plain": lambda nc, **kw: RegNetYTeacher(nc, use_se=False, use_rope=False,
                                                     use_eca=False, **kw),
    # baseline teacher from the paper's Table 7 / Table 10
    "mobilenet_v2": lambda nc, **kw: MobileNetV2Teacher(nc, **kw),
}

STUDENTS = {
    "aekdlight": lambda nc, **kw: AEKDLightStudent(nc, **kw),
}


def build_model(kind: str, arch: str, num_classes: int, **kwargs):
    table = TEACHERS if kind == "teacher" else STUDENTS
    if arch not in table:
        raise KeyError(f"Unknown {kind} arch '{arch}'. Options: {list(table)}")
    return table[arch](num_classes, **kwargs)


__all__ = ["SEBlock", "ECA", "CBAM", "RoPEAttention2D", "RegNetYTeacher",
           "MobileNetV2Teacher", "AEKDLightStudent", "build_model", "TEACHERS", "STUDENTS"]
