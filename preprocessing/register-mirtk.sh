#!/bin/bash

# ============================================================
# FOLDERS
# ============================================================

FOLDER_INPUT=./data/dhcp-orig
FOLDER_OUTPUT_DIR=./data/preprocessing/output-data-preproc-mirtk
TEMPLATE=./data/preprocessing/templates/t2-t36.00-pad.nii.gz


echo ""
echo "# # # Collecting from: ${FOLDER_INPUT}"
echo "# # # Saving into    : ${FOLDER_OUTPUT_DIR}"
echo ""


# ============================================================
# LOOP THROUGH ALL SUBJECT/SESSION FOLDERS
#
# Expected structure:
#
# FOLDER_INPUT/
#   sub-CC00856XX15_ses-3530/
#       *preproc_masked.nii.gz
#       sub-CC00856XX15_ses-3530-label-bounti-tr_pad_to_256.nii.gz
#
#   sub-CC00857XX16_ses-3531/
#       *preproc_masked.nii.gz
#
# ============================================================

for SUBJECT_SESSION_DIR in "${FOLDER_INPUT}"/sub-*_ses-*
do

    # Make sure this is a directory
    [ -d "$SUBJECT_SESSION_DIR" ] || continue


    # Get the folder name:
    # e.g. sub-CC00856XX15_ses-3530
    SUBJECT_SESSION=$(basename "$SUBJECT_SESSION_DIR")


    echo "-------------------------------------------------------"
    echo "Subject/session: ${SUBJECT_SESSION}"
    echo "Input directory: ${SUBJECT_SESSION_DIR}"


    # ========================================================
    # FIND PREPROCESSED T2 IMAGE
    #
    # Looks for:
    #
    # sub-XXX_ses-XXX/*preproc_masked.nii.gz
    #
    # ========================================================

    FILE=$(find "${SUBJECT_SESSION_DIR}" \
        -maxdepth 1 \
        -type f \
        -name "*preproc_masked.nii.gz" \
        | head -n 1)


    # ========================================================
    # CHECK T2 FILE EXISTS
    # ========================================================

    if [ -z "$FILE" ]; then

        echo ">>> No *preproc_masked.nii.gz found."
        echo ">>> Skipping ${SUBJECT_SESSION}."
        echo ""

        continue

    fi


    echo "T2 image found:"
    echo "    ${FILE}"


    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    FOLDER_OUTPUT="${FOLDER_OUTPUT_DIR}/${SUBJECT_SESSION}"

    mkdir -p "${FOLDER_OUTPUT}"

    echo "Saving data in:"
    echo "    ${FOLDER_OUTPUT}"


    # ========================================================
    # CHECK IF REGISTRATION ALREADY EXISTS
    # ========================================================

    FILE2="${FOLDER_OUTPUT}/${SUBJECT_SESSION}_affine.dof"

    if [ -f "$FILE2" ]; then

        echo ">>> Registration already done."
        echo ">>> Skipping ${SUBJECT_SESSION}."
        echo ""

        continue

    fi


    # ========================================================
    # REGISTER T2 TO 36w TEMPLATE
    # ========================================================

    echo ""
    echo "1.a) Registering T2 to 36w template"

    mirtk register \
        "${TEMPLATE}" \
        "${FILE}" \
        -model Rigid+Affine \
        -dofout "${FOLDER_OUTPUT}/${SUBJECT_SESSION}_affine.dof"


    # ========================================================
    # TRANSFORM T2
    # ========================================================

    echo ""
    echo "1.b) Transforming T2 to template space"

    mirtk transform-image \
        "${FILE}" \
        "${FOLDER_OUTPUT}/${SUBJECT_SESSION}_aligned.nii.gz" \
        -target "${TEMPLATE}" \
        -dofin "${FOLDER_OUTPUT}/${SUBJECT_SESSION}_affine.dof" \
        -interp linear


    # ========================================================
    # TRANSFORM BOUNTI LABEL
    #
    # Expected label:
    #
    # sub-XXX_ses-XXX-label-bounti-tr_pad_to_256.nii.gz
    #
    # ========================================================

    FILE_LABEL="${SUBJECT_SESSION_DIR}/${SUBJECT_SESSION}-label-bounti-tr_pad_to_256.nii.gz"


    if [ -f "$FILE_LABEL" ]; then

        echo ""
        echo "1.c) Transforming BOUNTI labels to template space"

        mirtk transform-image \
            "${FILE_LABEL}" \
            "${FOLDER_OUTPUT}/${SUBJECT_SESSION}_label-bounti-tr_aligned.nii.gz" \
            -target "${TEMPLATE}" \
            -dofin "${FOLDER_OUTPUT}/${SUBJECT_SESSION}_affine.dof" \
            -labels

    else

        echo ""
        echo ">>> BOUNTI label not found:"
        echo "    ${FILE_LABEL}"
        echo ">>> Skipping label transformation."

    fi


    # ========================================================
    # FINISHED
    # ========================================================

    echo ""
    echo "#########################################"
    echo "Finished: ${SUBJECT_SESSION}"
    echo "#########################################"
    echo ""

    # Uncomment to test only the first subject/session:
    # exit 0

done


echo ""
echo "################### DONE ######################"
