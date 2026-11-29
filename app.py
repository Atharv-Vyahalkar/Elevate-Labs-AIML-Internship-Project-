
import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image, UnidentifiedImageError
from pathlib import Path


# PAGE CONFIGURATION


st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="wide"
)

# VISUAL FOUNDATION

st.markdown(
    """
    <style>
    :root {
        --pc-forest: #174D35;
        --pc-forest-deep: #103B29;
        --pc-sage: #A8C5AE;
        --pc-sage-light: #EDF4EE;
        --pc-page: #F7FAF7;
        --pc-ink: #26372D;
        --pc-muted: #65756B;
        --pc-border: #DCE7DE;
        --pc-white: #ffffff;
    }

    .stApp {
        background: var(--pc-page);
        color: var(--pc-ink);
        font-family: "Aptos", "Segoe UI", system-ui, sans-serif;
    }

    [data-testid="stAppViewContainer"] {
        background: var(--pc-page);
    }

    [data-testid="stHeader"] {
        display: none;
    }

    .block-container {
        max-width: 1280px;
        padding: 1rem 2.5rem 3.5rem;
    }

    h1, h2, h3, h4 {
        color: var(--pc-forest-deep);
        letter-spacing: -0.035em;
    }

    p, label {
        color: var(--pc-ink);
    }

    a:focus-visible {
        border-radius: 0.25rem;
        outline: 3px solid var(--pc-forest);
        outline-offset: 3px;
    }

    a[data-testid="stSkipToContent"] {
        background: var(--pc-white);
        color: var(--pc-forest) !important;
    }

    [data-testid="stHeaderActionElements"] a {
        color: var(--pc-forest) !important;
    }

    [data-testid="stHeaderActionElements"] a:hover,
    [data-testid="stHeaderActionElements"] a:focus-visible {
        color: var(--pc-forest-deep) !important;
    }

    .pc-nav {
        display: flex;
        align-items: center;
        justify-content: space-between;
        min-height: 4.5rem;
        gap: 1.5rem;
        padding: 0.65rem 0;
        border-bottom: 1px solid var(--pc-border);
        margin-bottom: clamp(2.2rem, 5vw, 4rem);
    }

    .pc-brand {
        display: inline-flex;
        align-items: center;
        gap: 0.75rem;
        color: var(--pc-forest-deep);
        font-size: 1.08rem;
        font-weight: 760;
        letter-spacing: -0.03em;
        white-space: nowrap;
    }

    .pc-brand-mark {
        display: grid;
        width: 2.45rem;
        height: 2.45rem;
        place-items: center;
        border: 1px solid rgb(255 255 255 / 28%);
        border-radius: 0.8rem;
        background: var(--pc-forest);
        color: var(--pc-white);
    }

    .pc-brand-mark svg {
        display: block;
        width: 1.45rem;
        height: 1.45rem;
    }

    .pc-nav-links {
        display: flex;
        align-items: center;
        gap: clamp(1.1rem, 3vw, 2.5rem);
    }

    .pc-nav a {
        position: relative;
        padding: 0.55rem 0.15rem;
        color: var(--pc-muted);
        font-size: 0.9rem;
        font-weight: 600;
        text-decoration: none;
        transition: color 160ms ease, background-color 160ms ease;
    }

    .pc-nav a::after {
        position: absolute;
        right: 0.15rem;
        bottom: 0.2rem;
        left: 0.15rem;
        height: 2px;
        border-radius: 2px;
        background: var(--pc-sage);
        content: "";
        transform: scaleX(0);
        transform-origin: left;
        transition: transform 160ms ease;
    }

    .pc-nav a[aria-current="page"] {
        color: var(--pc-forest-deep);
        font-weight: 700;
    }

    .pc-nav a[aria-current="page"]::after,
    .pc-nav a:hover::after,
    .pc-nav a:focus-visible::after {
        transform: scaleX(1);
    }

    .pc-nav a:hover {
        color: var(--pc-forest-deep);
    }

    .pc-nav a:focus-visible {
        border-radius: 0.25rem;
        outline: 2px solid var(--pc-forest);
        outline-offset: 3px;
    }

    .pc-hero-copy {
        padding: clamp(0.5rem, 1.2vw, 1rem) 0.5rem;
    }

    .pc-eyebrow {
        margin: 0 0 1rem;
        color: var(--pc-forest);
        font-size: 0.76rem;
        font-weight: 750;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }

    .pc-hero-title {
        max-width: 15ch;
        margin: 0;
        color: var(--pc-forest-deep);
        font-size: clamp(2.55rem, 4.35vw, 3.8rem);
        font-weight: 740;
        letter-spacing: -0.055em;
        line-height: 1.02;
    }

    .pc-hero-description {
        max-width: 44ch;
        margin: 1.25rem 0 1.6rem;
        color: var(--pc-muted);
        font-size: 1.06rem;
        line-height: 1.72;
    }

    .pc-hero-link {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-height: 2.9rem;
        padding: 0.78rem 1.2rem;
        border: 1px solid var(--pc-forest);
        border-radius: 0.72rem;
        background: var(--pc-forest);
        color: var(--pc-white) !important;
        font-size: 0.93rem;
        font-weight: 650;
        text-decoration: none !important;
        transition: background-color 160ms ease, transform 160ms ease,
            box-shadow 160ms ease;
    }

    .pc-hero-link:hover {
        transform: translateY(-2px);
        background: var(--pc-forest-deep);
        box-shadow: 0 8px 18px rgb(23 77 53 / 16%);
    }

    .pc-hero-link:active {
        transform: translateY(0) scale(0.99);
        background: #0b2f20;
    }

    .pc-hero-link:focus-visible {
        outline: 3px solid var(--pc-forest);
        outline-offset: 3px;
    }

    .st-key-hero_visual,
    .st-key-upload_card,
    .st-key-preview_card {
        min-height: 100%;
        padding: clamp(1rem, 2vw, 1.35rem);
        border: 1px solid var(--pc-border);
        border-radius: 1.15rem;
        background: var(--pc-white);
        box-shadow: 0 14px 36px rgb(23 77 53 / 7%);
    }

    .st-key-hero_visual {
        max-width: 35rem;
        margin-left: auto;
        padding: 0.75rem;
        border-color: #D4E1D6;
        border-radius: 1.35rem;
        overflow: hidden;
        box-shadow: 0 18px 42px rgb(23 77 53 / 9%),
            0 2px 8px rgb(23 77 53 / 4%);
    }

    .st-key-hero_visual [data-testid="stImage"] img {
        width: 100%;
        height: clamp(16rem, 24vw, 20rem);
        border: 1px solid var(--pc-border);
        border-radius: 1rem;
        object-fit: cover;
        object-position: center;
    }

    .pc-visual-caption {
        padding: 0.75rem 0.35rem 0.15rem;
        color: var(--pc-muted);
        font-size: 0.82rem;
        line-height: 1.5;
    }

    .pc-visual-caption a {
        color: var(--pc-forest);
        font-weight: 600;
        text-decoration-color: var(--pc-sage);
        text-underline-offset: 0.2em;
    }

    .pc-visual-caption a:hover,
    .pc-visual-caption a:focus-visible {
        color: var(--pc-forest-deep);
    }

    .pc-section-heading {
        margin: clamp(2.5rem, 5vw, 4rem) 0 1.15rem;
    }

    .pc-section-heading h2 {
        margin: 0;
        color: var(--pc-forest-deep);
        font-size: clamp(1.6rem, 3vw, 2.15rem);
        font-weight: 700;
        letter-spacing: -0.045em;
    }

    .pc-section-heading p {
        max-width: 62ch;
        margin: 0.5rem 0 0;
        color: var(--pc-muted);
        font-size: 0.98rem;
        line-height: 1.6;
    }

    .st-key-upload_card h3,
    .st-key-preview_card h3 {
        margin-top: 0.2rem;
        font-size: 1.15rem;
        letter-spacing: -0.025em;
    }

    .st-key-upload_card {
        padding: clamp(1.35rem, 2.5vw, 2rem);
    }

    .pc-upload-mark {
        display: grid;
        width: 3rem;
        height: 3rem;
        margin-bottom: 0.8rem;
        place-items: center;
        border: 1px solid var(--pc-border);
        border-radius: 50%;
        background: var(--pc-sage-light);
        color: var(--pc-forest);
        font-size: 1.8rem;
        font-weight: 700;
        line-height: 1;
    }

    .st-key-upload_card [data-testid="stFileUploaderDropzone"] {
        min-height: 13rem;
        padding: 1.25rem;
        border: 1px dashed var(--pc-sage);
        border-radius: 0.9rem;
        background: var(--pc-sage-light);
        transition: border-color 160ms ease, background-color 160ms ease;
    }

    .st-key-upload_card [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--pc-forest);
        background: #e6f0e8;
    }

    .st-key-upload_card [data-testid="stFileUploaderDropzone"]:focus-within {
        border-color: var(--pc-forest);
        outline: 3px solid var(--pc-forest);
        outline-offset: 2px;
    }

    .st-key-upload_card [data-testid="stFileUploaderDropzoneInstructions"],
    .st-key-upload_card [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: var(--pc-ink);
    }

    .st-key-upload_card [data-testid="stFileUploaderDropzone"] button {
        border: 1px solid var(--pc-forest);
        border-radius: 0.65rem;
        background: var(--pc-forest);
        color: var(--pc-white);
        font-weight: 700;
        transition: background-color 160ms ease, color 160ms ease,
            border-color 160ms ease, transform 160ms ease;
    }

    .st-key-upload_card [data-testid="stFileUploaderDropzone"] button p {
        color: var(--pc-white);
        font-weight: 700;
    }

    .st-key-upload_card [data-testid="stFileUploaderDropzone"] button:hover:not(:disabled) {
        border-color: var(--pc-forest-deep);
        background: var(--pc-forest-deep);
        color: var(--pc-white);
    }

    .st-key-upload_card [data-testid="stFileUploaderDropzone"] button:hover:not(:disabled) p {
        color: var(--pc-white);
    }

    .st-key-upload_card [data-testid="stFileUploaderDropzone"] button:active:not(:disabled) {
        transform: translateY(1px);
        background: #0b2f20;
    }

    .st-key-upload_card [data-testid="stFileUploaderDropzone"] button:active:not(:disabled) p {
        color: var(--pc-white);
    }

    .st-key-upload_card [data-testid="stBaseButton-minimal"] {
        min-width: 2.25rem;
        min-height: 2.25rem;
        border: 1px solid var(--pc-forest);
        border-radius: 0.6rem;
        background: #E8F3EA;
        color: var(--pc-forest);
        transition: background-color 160ms ease, color 160ms ease,
            border-color 160ms ease, transform 160ms ease;
    }

    .st-key-upload_card [data-testid="stBaseButton-minimal"]:hover:not(:disabled) {
        border-color: var(--pc-forest-deep);
        background: #D8EADD;
        color: var(--pc-forest-deep);
    }

    .st-key-upload_card [data-testid="stBaseButton-minimal"]:active:not(:disabled) {
        transform: translateY(1px);
        background: #CFE3D4;
    }

    .st-key-upload_card [data-testid="stBaseButton-borderlessIcon"] {
        border: 1px solid var(--pc-forest);
        border-radius: 0.65rem;
        background: var(--pc-forest);
        color: var(--pc-white);
        font-weight: 700;
        transition: background-color 160ms ease, color 160ms ease,
            border-color 160ms ease, transform 160ms ease;
    }

    .st-key-upload_card [data-testid="stBaseButton-borderlessIcon"]:hover:not(:disabled) {
        border-color: var(--pc-forest-deep);
        background: var(--pc-forest-deep);
        color: var(--pc-white);
    }

    .st-key-upload_card [data-testid="stBaseButton-borderlessIcon"]:active:not(:disabled) {
        transform: translateY(1px);
        background: #0b2f20;
    }

    [data-testid="stButton"] > button {
        min-height: 2.75rem;
        border-radius: 0.72rem;
        font-weight: 700;
        transition: background-color 160ms ease, color 160ms ease,
            border-color 160ms ease, transform 160ms ease, box-shadow 160ms ease;
    }

    .st-key-predict_disease [data-testid="stBaseButton-primary"] {
        min-height: 2.9rem;
        border: 1px solid var(--pc-forest);
        background: var(--pc-forest);
        color: var(--pc-white);
        font-weight: 700;
    }

    .st-key-predict_disease [data-testid="stBaseButton-primary"] p {
        color: var(--pc-white);
        font-weight: 700;
    }

    .st-key-predict_disease [data-testid="stBaseButton-primary"]:hover:not(:disabled) {
        transform: translateY(-1px);
        border-color: var(--pc-forest-deep);
        background: var(--pc-forest-deep);
        color: var(--pc-white);
        box-shadow: 0 7px 16px rgb(23 77 53 / 15%);
    }

    .st-key-predict_disease [data-testid="stBaseButton-primary"]:hover:not(:disabled) p,
    .st-key-predict_disease [data-testid="stBaseButton-primary"]:active:not(:disabled) p {
        color: var(--pc-white);
    }

    .st-key-predict_disease [data-testid="stBaseButton-primary"]:active:not(:disabled) {
        transform: translateY(0) scale(0.99);
        border-color: #0b2f20;
        background: #0b2f20;
        color: var(--pc-white);
    }

    .st-key-remove_uploaded_image [data-testid="stBaseButton-secondary"] {
        min-height: 2.75rem;
        border: 1px solid var(--pc-forest);
        border-radius: 0.72rem;
        background: #E8F3EA;
        color: var(--pc-forest);
        font-weight: 700;
        transition: background-color 160ms ease, color 160ms ease,
            border-color 160ms ease, transform 160ms ease, box-shadow 160ms ease;
    }

    .st-key-remove_uploaded_image [data-testid="stBaseButton-secondary"] p {
        color: var(--pc-forest);
        font-weight: 700;
    }

    .st-key-remove_uploaded_image [data-testid="stBaseButton-secondary"]:hover:not(:disabled) {
        border-color: var(--pc-forest-deep);
        background: #D8EADD;
        color: var(--pc-forest-deep);
        box-shadow: 0 4px 10px rgb(23 77 53 / 10%);
    }

    .st-key-remove_uploaded_image [data-testid="stBaseButton-secondary"]:hover:not(:disabled) p,
    .st-key-remove_uploaded_image [data-testid="stBaseButton-secondary"]:active:not(:disabled) p {
        color: var(--pc-forest-deep);
    }

    .st-key-remove_uploaded_image [data-testid="stBaseButton-secondary"]:active:not(:disabled) {
        transform: translateY(1px);
        background: #CFE3D4;
    }

    .st-key-predict_disease [data-testid="stBaseButton-primary"]:focus-visible,
    .st-key-remove_uploaded_image [data-testid="stBaseButton-secondary"]:focus-visible,
    .st-key-upload_card [data-testid="stFileUploaderDropzone"] button:focus-visible,
    .st-key-upload_card [data-testid="stBaseButton-minimal"]:focus-visible,
    .st-key-upload_card [data-testid="stBaseButton-borderlessIcon"]:focus-visible,
    .st-key-hero_visual [data-testid="stBaseButton-elementToolbar"]:focus-visible,
    .st-key-preview_card [data-testid="stBaseButton-elementToolbar"]:focus-visible {
        outline: 3px solid var(--pc-forest);
        outline-offset: 2px;
    }

    .st-key-hero_visual [data-testid="stBaseButton-elementToolbar"],
    .st-key-preview_card [data-testid="stBaseButton-elementToolbar"] {
        border: 1px solid var(--pc-forest);
        border-radius: 0.6rem;
        background: #E8F3EA;
        color: var(--pc-forest);
        box-shadow: 0 2px 8px rgb(23 77 53 / 12%);
        transition: background-color 160ms ease, color 160ms ease,
            border-color 160ms ease, transform 160ms ease;
    }

    .st-key-hero_visual [data-testid="stBaseButton-elementToolbar"]:hover,
    .st-key-preview_card [data-testid="stBaseButton-elementToolbar"]:hover {
        border-color: var(--pc-forest-deep);
        background: #D8EADD;
        color: var(--pc-forest-deep);
    }

    .st-key-hero_visual [data-testid="stBaseButton-elementToolbar"]:active,
    .st-key-preview_card [data-testid="stBaseButton-elementToolbar"]:active {
        transform: translateY(1px);
        background: #CFE3D4;
    }

    .st-key-preview_card [data-testid="stImage"] img {
        border: 1px solid var(--pc-border);
        border-radius: 0.85rem;
    }

    .pc-preview-empty {
        display: grid;
        min-height: 15rem;
        place-items: center;
        padding: 1.5rem;
        border: 1px dashed var(--pc-sage);
        border-radius: 0.9rem;
        background: var(--pc-sage-light);
        color: var(--pc-muted);
        text-align: center;
    }

    .pc-preview-empty strong {
        display: block;
        margin-bottom: 0.4rem;
        color: var(--pc-forest-deep);
        font-size: 1rem;
    }

    [data-testid="stProgress"] > div > div {
        background-color: var(--pc-forest);
    }

    .pc-results-heading {
        margin: 0 0 1.25rem;
    }

    .pc-results-heading p {
        margin: 0.35rem 0 0;
        color: var(--pc-muted);
    }

    .st-key-result_image_card,
    .st-key-prediction_summary,
    .st-key-all_class_scores,
    .st-key-top_prediction_1,
    .st-key-top_prediction_2,
    .st-key-top_prediction_3 {
        border-color: var(--pc-border);
        border-radius: 1rem;
        background: var(--pc-white);
        box-shadow: 0 12px 30px rgb(23 77 53 / 6%);
    }

    .st-key-result_image_card,
    .st-key-prediction_summary,
    .st-key-all_class_scores {
        padding: clamp(1rem, 2vw, 1.4rem);
    }

    .st-key-result_image_card [data-testid="stImage"] img {
        max-height: 25rem;
        border: 1px solid var(--pc-border);
        border-radius: 0.85rem;
        object-fit: contain;
    }

    .pc-result-kicker,
    .pc-rank-label {
        margin: 0 0 0.6rem;
        color: var(--pc-forest);
        font-size: 0.78rem;
        font-weight: 750;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }

    .pc-result-disease {
        margin: 0 0 1.1rem;
        color: var(--pc-forest-deep);
        font-size: clamp(1.7rem, 3vw, 2.45rem);
        font-weight: 750;
        letter-spacing: -0.045em;
        line-height: 1.12;
        overflow-wrap: anywhere;
    }

    .pc-result-score {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 1rem;
        margin: 0 0 1rem;
        padding: 1rem 1.1rem;
        border: 1px solid var(--pc-border);
        border-radius: 0.8rem;
        background: var(--pc-sage-light);
        color: var(--pc-forest-deep);
    }

    .pc-result-score strong {
        color: var(--pc-forest);
        font-size: clamp(1.55rem, 3vw, 2rem);
        font-weight: 800;
        line-height: 1;
        white-space: nowrap;
    }

    .pc-result-note {
        margin: 0 0 1.15rem;
        color: var(--pc-muted);
        font-size: 0.92rem;
        line-height: 1.6;
    }

    .pc-results-reset {
        display: inline-flex;
        align-items: center;
        min-height: 2.7rem;
        padding: 0.65rem 1rem;
        border: 1px solid var(--pc-forest);
        border-radius: 0.7rem;
        background: #E8F3EA;
        color: var(--pc-forest) !important;
        font-weight: 700;
        text-decoration: none !important;
        transition: background-color 160ms ease, color 160ms ease,
            border-color 160ms ease, transform 160ms ease;
    }

    .pc-results-reset:hover {
        border-color: var(--pc-forest-deep);
        background: #D8EADD;
        color: var(--pc-forest-deep) !important;
        transform: translateY(-1px);
    }

    .pc-results-reset:active {
        background: #CFE3D4;
        transform: translateY(1px);
    }

    .pc-results-reset:focus-visible {
        outline: 3px solid var(--pc-forest);
        outline-offset: 3px;
    }

    .st-key-top_prediction_1,
    .st-key-top_prediction_2,
    .st-key-top_prediction_3 {
        min-height: 100%;
        padding: 1rem;
        transition: transform 160ms ease, box-shadow 160ms ease;
    }

    .st-key-top_prediction_1 {
        border-color: var(--pc-sage);
        background: var(--pc-sage-light);
    }

    .st-key-top_prediction_1:hover,
    .st-key-top_prediction_2:hover,
    .st-key-top_prediction_3:hover {
        box-shadow: 0 16px 34px rgb(23 77 53 / 10%);
        transform: translateY(-2px);
    }

    .pc-rank-name {
        min-height: 2.8rem;
        margin: 0.15rem 0 0.8rem;
        color: var(--pc-forest-deep);
        font-size: 1.03rem;
        font-weight: 700;
        line-height: 1.4;
        overflow-wrap: anywhere;
    }

    .pc-rank-score {
        margin: 0;
        color: var(--pc-forest);
        font-size: 1.35rem;
        font-weight: 800;
    }

    .pc-score-row {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 1rem;
        margin: 0.8rem 0 0.15rem;
        color: var(--pc-ink);
        font-size: 0.94rem;
        line-height: 1.4;
    }

    .pc-score-row span {
        overflow-wrap: anywhere;
    }

    .pc-score-row strong {
        flex: 0 0 auto;
        color: var(--pc-forest);
        font-weight: 750;
        white-space: nowrap;
    }

    .st-key-all_class_scores [data-testid="stProgress"] > div {
        border-radius: 999px;
        background: #E8F3EA;
    }

    .st-key-all_class_scores [data-testid="stProgress"] > div > div {
        border-radius: 999px;
        background: var(--pc-forest);
    }

    [class*="st-key-disease_guide_"],
    [class*="st-key-project_fact_"],
    .st-key-limitations_left,
    .st-key-limitations_right {
        border-color: var(--pc-border);
        border-radius: 1rem;
        background: var(--pc-white);
        box-shadow: 0 12px 30px rgb(23 77 53 / 6%);
    }

    [class*="st-key-disease_guide_"],
    [class*="st-key-project_fact_"],
    .st-key-limitations_left,
    .st-key-limitations_right {
        padding: 1rem;
    }

    [class*="st-key-disease_guide_"] [data-testid="stImage"] img {
        width: 100%;
        height: 12rem;
        max-height: 12rem;
        border: 1px solid var(--pc-border);
        border-radius: 0.8rem;
        object-fit: cover;
    }

    .pc-guide-description {
        margin-bottom: 0;
        color: var(--pc-muted);
        line-height: 1.6;
    }

    .pc-guide-image-missing {
        display: grid;
        min-height: 12rem;
        place-items: center;
        padding: 1rem;
        border: 1px dashed var(--pc-sage);
        border-radius: 0.8rem;
        background: var(--pc-sage-light);
        color: var(--pc-muted);
        text-align: center;
    }

    .pc-project-fact-label {
        margin: 0 0 0.65rem;
        color: var(--pc-muted);
        font-size: 0.82rem;
        font-weight: 650;
        line-height: 1.35;
    }

    .pc-project-fact-value {
        margin: 0;
        color: var(--pc-forest);
        font-size: clamp(1.1rem, 1.8vw, 1.45rem);
        font-weight: 800;
        line-height: 1.25;
        overflow-wrap: anywhere;
    }

    .pc-project-fact-detail {
        margin: 0.55rem 0 0;
        color: var(--pc-muted);
        font-size: 0.82rem;
        line-height: 1.45;
    }

    .pc-limitations-list {
        margin: 0;
        padding-left: 1.2rem;
        color: var(--pc-ink);
    }

    .pc-limitations-list li {
        padding-left: 0.25rem;
        line-height: 1.55;
    }

    .pc-limitations-list li + li {
        margin-top: 0.65rem;
    }

    @media (max-width: 640px) {
        .block-container {
            padding: 0.5rem 1rem 2.5rem;
        }

        .pc-nav {
            min-height: 0;
            margin-bottom: 2rem;
        }

        .pc-nav-links {
            flex-wrap: wrap;
            justify-content: flex-end;
            gap: 0.6rem 1rem;
        }

        .st-key-hero_visual [data-testid="stImage"] img {
            height: min(55vw, 18rem);
        }

        .pc-hero-title {
            max-width: 15ch;
            font-size: clamp(2.3rem, 10vw, 3.15rem);
        }

        .pc-hero-copy {
            padding: 0.5rem 0;
        }

        .st-key-hero_visual,
        .st-key-upload_card,
        .st-key-preview_card {
            padding: 1rem;
            border-radius: 1rem;
        }

        .st-key-upload_card [data-testid="stFileUploaderDropzone"] {
            min-height: 11rem;
            padding: 0.85rem;
        }

        .st-key-top_prediction_1,
        .st-key-top_prediction_2,
        .st-key-top_prediction_3 {
            min-height: 0;
        }

        .pc-rank-name {
            min-height: 0;
        }

        .pc-score-row {
            align-items: flex-start;
        }

        [class*="st-key-disease_guide_"] [data-testid="stImage"] img,
        .pc-guide-image-missing {
            height: 10rem;
            min-height: 10rem;
        }

        [class*="st-key-project_fact_"] {
            min-height: 0;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        .pc-nav a,
        .pc-nav a::after,
        .pc-hero-link,
        .pc-results-reset,
        .st-key-top_prediction_1,
        .st-key-top_prediction_2,
        .st-key-top_prediction_3,
        .st-key-upload_card [data-testid="stFileUploaderDropzone"],
        .st-key-upload_card [data-testid="stFileUploaderDropzone"] button,
        .st-key-upload_card [data-testid="stBaseButton-minimal"],
        .st-key-upload_card [data-testid="stBaseButton-borderlessIcon"],
        .st-key-predict_disease [data-testid="stBaseButton-primary"],
        .st-key-remove_uploaded_image [data-testid="stBaseButton-secondary"],
        .st-key-hero_visual [data-testid="stBaseButton-elementToolbar"],
        .st-key-preview_card [data-testid="stBaseButton-elementToolbar"] {
            transition: none;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# LOAD TRAINED MODEL

project_path = Path(__file__).resolve().parent

model_path = (
    project_path / "models" / "plant_disease_model.keras"
)

if not model_path.is_file():
    st.error(
        "The trained model is missing. Place "
        "`plant_disease_model.keras` in the project's `models/` folder."
    )
    st.stop()

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(model_path)

model = load_model()


# CLASS NAMES

class_names = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Septoria_leaf_spot"
]


# NAVIGATION AND HERO

st.markdown(
    """
    <header class="pc-nav" id="overview">
        <div class="pc-brand">
            <span class="pc-brand-mark" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M12 20v-7" stroke="currentColor" stroke-width="1.8"
                          stroke-linecap="round" />
                    <path d="M12 14c-4.2 0-7-2.5-7-6.5 4.2 0 7 2.5 7 6.5Z"
                          stroke="currentColor" stroke-width="1.8"
                          stroke-linecap="round" stroke-linejoin="round" />
                    <path d="M12 11c0-4.2 2.5-7 6.5-7 0 4.2-2.5 7-6.5 7Z"
                          stroke="currentColor" stroke-width="1.8"
                          stroke-linecap="round" stroke-linejoin="round" />
                </svg>
            </span>
            <span>PlantCare AI</span>
        </div>
        <nav class="pc-nav-links" aria-label="Page navigation">
            <a href="#overview" aria-current="page">Overview</a>
            <a href="https://www.kaggle.com/datasets/emmarex/plantdisease"
               target="_blank" rel="noopener noreferrer">PlantVillage dataset</a>
        </nav>
    </header>
    """,
    unsafe_allow_html=True,
)

hero_copy, hero_visual = st.columns(
    [1.1, 0.9],
    gap="large",
    vertical_alignment="center",
    wrap=True,
)

with hero_copy:
    st.markdown(
        """
        <section class="pc-hero-copy">
            <p class="pc-eyebrow">Tomato leaf screening</p>
            <h1 class="pc-hero-title">Clearer insight for tomato leaves</h1>
            <p class="pc-hero-description">
                Upload a leaf image to see which of five PlantVillage
                categories it most closely resembles.
            </p>
            <a class="pc-hero-link" href="#leaf-upload">Upload a leaf</a>
        </section>
        """,
        unsafe_allow_html=True,
    )

hero_image_path = project_path / "assets" / "hero_leaf.jpg"
with hero_visual:
    with st.container(key="hero_visual", border=True):
        if hero_image_path.is_file():
            st.image(str(hero_image_path), width="stretch")
            st.markdown(
                '<p class="pc-visual-caption">'
                'Tomato foliage in natural light. Photo by '
                '<a href="https://commons.wikimedia.org/wiki/File:Tomato_Plant_Leaves_02.jpg" '
                'target="_blank" rel="noopener noreferrer">Sabina Bajracharya</a>, '
                'licensed under <a href="https://creativecommons.org/licenses/by-sa/4.0/" '
                'target="_blank" rel="noopener noreferrer">CC BY-SA 4.0</a>.'
                "</p>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="pc-guide-image-missing">
                    Hero image unavailable. The application can still be used.
                </div>
                """,
                unsafe_allow_html=True,
            )


# IMAGE UPLOAD

st.markdown('<div id="leaf-upload"></div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="pc-section-heading">
        <h2>Check a tomato leaf</h2>
        <p>Choose a clear JPG, JPEG or PNG image to preview it before analysis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

upload_column, preview_column = st.columns(
    [1, 1],
    gap="large",
    vertical_alignment="top",
    wrap=True,
)

if "leaf_upload_version" not in st.session_state:
    st.session_state["leaf_upload_version"] = 0


def clear_uploaded_image():
    st.session_state["leaf_upload_version"] += 1


with upload_column:
    with st.container(key="upload_card", border=True):
        st.markdown(
            '<div class="pc-upload-mark" aria-hidden="true">↑</div>',
            unsafe_allow_html=True,
        )
        st.markdown("### Upload a leaf photo")
        st.caption(
            "Choose a clear, well-lit tomato leaf photo, or drop it below."
        )
        uploaded_file = st.file_uploader(
            "Choose a tomato leaf photo",
            type=["jpg", "jpeg", "png"],
            key=f"leaf_upload_{st.session_state['leaf_upload_version']}",
            label_visibility="collapsed",
        )
        if uploaded_file is None:
            st.caption("JPG, JPEG and PNG files are supported.")
        else:
            st.caption("Choose another image here to replace the current one.")

image = None
image_error = False
if uploaded_file is not None:
    try:
        uploaded_file.seek(0)
        with Image.open(uploaded_file) as candidate_image:
            candidate_image.verify()
        uploaded_file.seek(0)
        image = Image.open(uploaded_file).convert("RGB")
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
    ):
        image_error = True
    finally:
        uploaded_file.seek(0)

with preview_column:
    with st.container(key="preview_card", border=True):
        st.markdown("### Image preview")
        if image is not None:
            st.image(
                image,
                caption="Selected tomato leaf",
                width="stretch",
            )
            st.button(
                "Remove image",
                key="remove_uploaded_image",
                type="secondary",
                on_click=clear_uploaded_image,
            )
        elif image_error:
            st.error(
                "This file could not be read as an image. "
                "Choose a valid JPG, JPEG or PNG file."
            )
            st.button(
                "Remove image",
                key="remove_uploaded_image",
                type="secondary",
                on_click=clear_uploaded_image,
            )
        else:
            st.markdown(
                """
                <div class="pc-preview-empty">
                    <div>
                        <strong>Your image will appear here</strong>
                        Preview the selected leaf before requesting a prediction.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# IMAGE PREVIEW AND PREDICTION

if uploaded_file is not None and image is not None:

    if st.button("Predict Disease", type="primary", key="predict_disease"):

        with st.spinner("Analyzing leaf image..."):

            # Resize image
            resized_image = image.resize((128, 128))

            # Convert to numerical array
            image_array = np.array(
                resized_image,
                dtype=np.float32
            )

            # Normalize image
            image_array = image_array / 255.0

            # Add batch dimension
            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # Make prediction
            predictions = model.predict(
                image_array,
                verbose=0
            )

            # Find predicted class
            predicted_index = np.argmax(
                predictions[0]
            )

            predicted_class = class_names[
                predicted_index
            ]

            confidence = (
                predictions[0][predicted_index] * 100
            )

        
        # DISPLAY RESULTS

        st.divider()
        st.markdown(
            """
            <div class="pc-results-heading">
                <h2>Prediction results</h2>
                <p>Model output for the leaf image you uploaded.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        result_image_column, result_summary_column = st.columns(
            [0.9, 1.1],
            gap="large",
            vertical_alignment="top",
            wrap=True,
        )

        with result_image_column:
            with st.container(key="result_image_card", border=True):
                st.markdown("### Analyzed leaf")
                st.image(
                    image,
                    caption="Image used for this model output",
                    width="stretch",
                )

        display_class = predicted_class.replace("_", " ").title()
        with result_summary_column:
            with st.container(key="prediction_summary", border=True):
                st.markdown(
                    '<p class="pc-result-kicker">Model prediction</p>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<h3 class="pc-result-disease">{display_class}</h3>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"""
                    <div class="pc-result-score">
                        <span>Top class Softmax score</span>
                        <strong>{confidence:.2f}%</strong>
                    </div>
                    <p class="pc-result-note">
                        Softmax scores are relative outputs across these five
                        categories, not calibrated or guaranteed real-world
                        disease probabilities.
                    </p>
                    <a class="pc-results-reset" href="#leaf-upload">
                        Upload another image
                    </a>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("### Top three predictions")
        ranked_indices = np.argsort(-predictions[0], kind="stable")[:3]
        ranked_columns = st.columns(
            [1, 1, 1],
            gap="medium",
            vertical_alignment="top",
            wrap=True,
        )

        for rank, (column, class_index) in enumerate(
            zip(ranked_columns, ranked_indices),
            start=1,
        ):
            class_name = (
                class_names[int(class_index)].replace("_", " ").title()
            )
            score = float(predictions[0][class_index])
            with column:
                with st.container(
                    key=f"top_prediction_{rank}",
                    border=True,
                ):
                    st.markdown(
                        f'<p class="pc-rank-label">Rank {rank}</p>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<p class="pc-rank-name">{class_name}</p>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<p class="pc-rank-score">{score * 100:.2f}%</p>',
                        unsafe_allow_html=True,
                    )

        st.markdown("### All five class scores")
        with st.container(key="all_class_scores", border=True):
            for class_index, class_name in enumerate(class_names):
                score = float(predictions[0][class_index])
                st.markdown(
                    f"""
                    <div class="pc-score-row">
                        <span>{class_name.replace('_', ' ').title()}</span>
                        <strong>{score * 100:.2f}%</strong>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(score)

disease_guide = [
    {
        "key": "tomato_bacterial_spot",
        "display_name": "Tomato Bacterial Spot",
        "image_file": "bacterial_spot.jpg",
        "image_caption": (
            "Bacterial leaf spot on pepper, an alternate host."
        ),
        "description": (
            "Small, water-soaked spots may darken into brown or black lesions, "
            "sometimes surrounded by yellow halos."
        ),
    },
    {
        "key": "tomato_early_blight",
        "display_name": "Tomato Early Blight",
        "image_file": "early_blight.jpg",
        "image_caption": "Illustrative tomato leaf image.",
        "description": (
            "Older leaves often develop brown, target-like spots with "
            "concentric rings and yellowing around lesions."
        ),
    },
    {
        "key": "tomato_healthy",
        "display_name": "Tomato Healthy",
        "image_file": "healthy.jpg",
        "image_caption": "Tomato foliage.",
        "description": (
            "Leaves generally appear green and intact, without the "
            "characteristic lesions or discoloration represented by "
            "the disease categories."
        ),
    },
    {
        "key": "tomato_late_blight",
        "display_name": "Tomato Late Blight",
        "image_file": "late_blight.jpg",
        "image_caption": "Illustrative tomato leaf image.",
        "description": (
            "Irregular, water-soaked dark patches can enlarge into brown or "
            "black lesions. Pale growth may appear on leaf undersides in "
            "humid conditions."
        ),
    },
    {
        "key": "tomato_septoria_leaf_spot",
        "display_name": "Tomato Septoria Leaf Spot",
        "image_file": "septoria_leaf_spot.jpg",
        "image_caption": "Illustrative tomato leaf image.",
        "description": (
            "Numerous small, round spots typically have tan or gray centers, "
            "dark margins, and sometimes tiny dark specks."
        ),
    },
]

st.divider()
st.markdown(
    """
    <div class="pc-results-heading">
        <h2>Disease guide</h2>
        <p>Common visual signs represented by the five supported categories.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

disease_guide_root = project_path / "assets" / "disease_guide"
for row_start in range(0, len(disease_guide), 3):
    guide_row = disease_guide[row_start:row_start + 3]
    guide_columns = st.columns(
        len(guide_row),
        gap="medium",
        vertical_alignment="top",
        wrap=True,
    )
    for column, category in zip(guide_columns, guide_row):
        with column:
            with st.container(
                key=f"disease_guide_{category['key']}",
                border=True,
            ):
                st.markdown(f"#### {category['display_name']}")
                reference_image = disease_guide_root / category["image_file"]

                if reference_image.is_file():
                    st.image(
                        str(reference_image),
                        caption=category["image_caption"],
                        width="stretch",
                    )
                else:
                    st.markdown(
                        """
                        <div class="pc-guide-image-missing">
                            Reference image unavailable. The application
                            can still be used without it.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    f'<p class="pc-guide-description">{category["description"]}</p>',
                    unsafe_allow_html=True,
                )

st.divider()
st.markdown(
    """
    <div class="pc-results-heading">
        <h2>Project information</h2>
        <p>Model details and the previously recorded evaluation result.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

project_facts = [
    (
        "dataset",
        "Dataset",
        "PlantVillage",
        "Leaf image dataset",
    ),
    (
        "model",
        "Model",
        "CNN",
        "TensorFlow / Keras",
    ),
    (
        "image_dimensions",
        "Image dimensions",
        "128 × 128",
        "Model input size",
    ),
    (
        "categories",
        "Supported categories",
        "5",
        "Tomato leaf categories",
    ),
    (
        "test_accuracy",
        "Previously measured test accuracy",
        "94.47%",
        "Existing evaluation result",
    ),
]

fact_columns = st.columns(
    len(project_facts),
    gap="small",
    vertical_alignment="top",
    wrap=True,
)
for column, (key, label, value, detail) in zip(fact_columns, project_facts):
    with column:
        with st.container(key=f"project_fact_{key}", border=True):
            st.markdown(
                f"""
                <p class="pc-project-fact-label">{label}</p>
                <p class="pc-project-fact-value">{value}</p>
                <p class="pc-project-fact-detail">{detail}</p>
                """,
                unsafe_allow_html=True,
            )

st.divider()
st.markdown(
    """
    <div class="pc-results-heading">
        <h2>Limitations</h2>
        <p>Use predictions as a screening aid, not a confirmed diagnosis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

limitations = [
    "The application supports only the five tomato leaf categories listed in the disease guide.",
    "It performs single-label classification and returns one category, even when symptoms overlap.",
    "It may struggle with external images, image-quality differences, and overlapping disease symptoms.",
    "Model scores are relative outputs, not guaranteed real-world disease probabilities.",
    "This is an educational screening prototype, not a professional agricultural diagnosis.",
]
limitation_groups = [limitations[:3], limitations[3:]]
limitation_columns = st.columns(
    len(limitation_groups),
    gap="large",
    vertical_alignment="top",
    wrap=True,
)
for key, column, group in zip(
    ("left", "right"),
    limitation_columns,
    limitation_groups,
):
    with column:
        with st.container(key=f"limitations_{key}", border=True):
            items = "".join(f"<li>{limitation}</li>" for limitation in group)
            st.markdown(
                f'<ul class="pc-limitations-list">{items}</ul>',
                unsafe_allow_html=True,
            )

# FOOTER

st.divider()

st.caption(
    "PlantCare AI | CNN | TensorFlow | Streamlit"
)
