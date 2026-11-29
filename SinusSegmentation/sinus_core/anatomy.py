"""Sinus classes (names, label values, colors) shared by the algorithm and the Slicer glue."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SinusClass:
    id: int          # label value in the output labelmap
    key: str
    name_tr: str
    name_en: str
    color: tuple     # 0..1 RGB


SINUS_CLASSES = (
    SinusClass(1, "right_maxillary", "sağ sinus maxillaris", "right maxillary sinus", (0.20, 0.60, 0.20)),
    SinusClass(2, "left_maxillary", "sol sinus maxillaris", "left maxillary sinus", (0.90, 0.80, 0.30)),
    SinusClass(3, "right_frontal", "sağ sinus frontalis", "right frontal sinus", (0.80, 0.30, 0.20)),
    SinusClass(4, "left_frontal", "sol sinus frontalis", "left frontal sinus", (0.95, 0.55, 0.40)),
    SinusClass(5, "right_sphenoid", "sağ sinus sphenoidalis", "right sphenoid sinus", (0.20, 0.50, 0.80)),
    SinusClass(6, "left_sphenoid", "sol sinus sphenoidalis", "left sphenoid sinus", (0.45, 0.75, 0.95)),
    SinusClass(7, "right_ethmoid", "sağ cellulae ethmoidales", "right ethmoid cells", (0.60, 0.40, 0.75)),
    SinusClass(8, "left_ethmoid", "sol cellulae ethmoidales", "left ethmoid cells", (0.85, 0.65, 0.90)),
)

# Air pockets that were found but not assigned to a sinus (mastoid, middle ear,
# isolated nasal/oral air ...). Kept under their own label so the user can
# inspect or reassign them instead of losing them silently.
OTHER_CLASS_ID = 9
OTHER_NAME_TR = "diğer hava boşlukları"
OTHER_COLOR = (0.6, 0.6, 0.6)


def class_by_id(class_id):
    for c in SINUS_CLASSES:
        if c.id == class_id:
            return c
    return None


def class_name_tr(class_id):
    c = class_by_id(class_id)
    return c.name_tr if c else OTHER_NAME_TR
