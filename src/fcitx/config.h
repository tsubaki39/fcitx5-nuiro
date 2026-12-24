#pragma once

#include "catalog.h"
#include "decoder.h"

#include <fcitx-config/configuration.h>
#include <fcitx-config/enum.h>
#include <fcitx-utils/i18n.h>
#include <fcitx-utils/key.h>

namespace fcitx {
struct ModelChoices {
    std::vector<nuiro::ModelFile> files;
    bool skipDescription() const { return false; }
    bool skipSave() const { return false; }
    void dumpDescription(RawConfig &config) const {
        config.setValueByPath("IsEnum", "True");
        config.setValueByPath("Enum/0", "Automatic");
        config.setValueByPath("EnumI18n/0", _("Automatic"));
        for (size_t i = 0; i < files.size(); ++i) {
            auto key = std::to_string(i + 1);
            config.setValueByPath("Enum/" + key, files[i].id);
            config.setValueByPath("EnumI18n/" + key, files[i].name);
        }
    }
};

// clang-format off
using NuiroLayout = nuiro::Layout;
FCITX_CONFIG_ENUM_NAME_WITH_I18N(
    NuiroLayout,
    N_("Full Pinyin"),
    N_("Ziranma"),
    N_("Xiaohe")
)

enum class NuiroPreedit { Pinyin, Preview, Panel };
FCITX_CONFIG_ENUM_NAME_WITH_I18N(
    NuiroPreedit,
    N_("Pinyin"),
    N_("Commit preview"),
    N_("Candidate window only")
)

enum class NuiroSwitch { Raw, Default, Clear };
FCITX_CONFIG_ENUM_NAME_WITH_I18N(
    NuiroSwitch,
    N_("Commit current preedit"),
    N_("Commit default selection"),
    N_("Clear")
)

FCITX_CONFIGURATION(
    NuiroFuzzy,
    Option<bool> typo{
        this,
        "CommonTypo",
        _("Correct common typos"),
        true,
    };
    Option<bool> retroflex{
        this,
        "Retroflex",
        "z, c, s ↔ zh, ch, sh",
        false,
    };
    Option<bool> nasal{
        this,
        "Nasal",
        "an, en, in ↔ ang, eng, ing",
        false,
    };
    Option<bool> nl{
        this,
        "NL",
        "n ↔ l",
        false,
    };
    Option<bool> fh{
        this,
        "FH",
        "f ↔ h",
        false,
    };
)

FCITX_CONFIGURATION(
    NuiroConfig,
    OptionWithAnnotation<NuiroLayout, NuiroLayoutI18NAnnotation> layout{
        this,
        "Layout",
        _("Pinyin layout"),
        NuiroLayout::Full,
    };
    OptionWithAnnotation<std::string, ModelChoices> model{
        this,
        "Model",
        _("Language model"),
        "Automatic",
    };
    Option<int, IntConstrain> threads{
        this,
        "Threads",
        _("Inference threads"),
        4,
        IntConstrain(1, 16),
    };
    Option<int, IntConstrain> beam{
        this,
        "BeamWidth",
        _("Beam width"),
        nuiro::maxBeamWidth,
        IntConstrain(1, nuiro::maxBeamWidth),
    };
    Option<bool> useContext{
        this,
        "UseContext",
        _("Use preceding text for conversion"),
        true,
    };
    Option<bool> moegirl{
        this,
        "Moegirl",
        _("Use Moegirlpedia dictionary"),
        true,
    };
    Option<bool> learning{
        this,
        "Learning",
        _("Learn corrections"),
        true,
    };

    Option<int, IntConstrain> pageSize{
        this,
        "PageSize",
        _("Candidates per page"),
        7,
        IntConstrain(3, 10),
    };
    Option<int, IntConstrain> sentences{
        this,
        "Sentences",
        _("Sentence candidates"),
        2,
        IntConstrain(1, 3),
    };
    OptionWithAnnotation<NuiroPreedit, NuiroPreeditI18NAnnotation> preedit{
        this,
        "PreeditMode",
        _("Embedded preedit"),
        NuiroPreedit::Pinyin,
    };
    Option<bool> fixCursor{
        this,
        "FixCursor",
        _("Keep the embedded cursor at the beginning"),
        false,
    };
    OptionWithAnnotation<NuiroSwitch, NuiroSwitchI18NAnnotation> switching{
        this,
        "SwitchInputMethodBehavior",
        _("When switching input methods"),
        NuiroSwitch::Raw,
    };

    Option<bool> abbreviation{
        this,
        "Abbreviation",
        _("Allow initials"),
        true,
    };
    Option<bool> completion{
        this,
        "Completion",
        _("Complete unfinished syllables"),
        true,
    };
    Option<NuiroFuzzy> fuzzy{
        this,
        "Fuzzy",
        _("Fuzzy Pinyin"),
    };
    Option<bool> punctuation{
        this,
        "Punctuation",
        _("Chinese punctuation"),
        true,
    };
    Option<bool> fullWidth{
        this,
        "FullWidth",
        _("Fullwidth characters"),
        false,
    };
    Option<bool> emoji{
        this,
        "Emoji",
        _("Show emoji"),
        true,
    };
    Option<bool> spell{
        this,
        "Spell",
        _("Show English candidates"),
        true,
    };
    Option<bool> quickPhrase{
        this,
        "QuickPhrase",
        _("Use v for Quick Phrase"),
        false,
    };
    Option<bool> keypad{
        this,
        "Keypad",
        _("Select candidates with the numeric keypad"),
        false,
    };
    Option<bool> undoSelection{
        this,
        "BackSpaceToUnselect",
        _("Undo selection with Backspace"),
        true,
    };

    KeyListOption prevPage{
        this,
        "PrevPage",
        _("Previous page"),
        {Key("minus"), Key("Up"), Key("KP_Up"), Key("Page_Up")},
        KeyListConstrain({KeyConstrainFlag::AllowModifierLess}),
    };
    KeyListOption nextPage{
        this,
        "NextPage",
        _("Next page"),
        {Key("equal"), Key("Down"), Key("KP_Down"), Key("Page_Down")},
        KeyListConstrain({KeyConstrainFlag::AllowModifierLess}),
    };
    KeyListOption prevItem{
        this,
        "PrevCandidate",
        _("Previous candidate"),
        {Key("Shift+Tab")},
        KeyListConstrain({KeyConstrainFlag::AllowModifierLess}),
    };
    KeyListOption nextItem{
        this,
        "NextCandidate",
        _("Next candidate"),
        {Key("Tab")},
        KeyListConstrain({KeyConstrainFlag::AllowModifierLess}),
    };
    KeyListOption select{
        this,
        "CurrentCandidate",
        _("Select current candidate"),
        {Key("space"), Key("KP_Space")},
        KeyListConstrain({KeyConstrainFlag::AllowModifierLess}),
    };
    KeyListOption second{
        this,
        "SecondCandidate",
        _("Select second candidate"),
        {},
        KeyListConstrain({KeyConstrainFlag::AllowModifierLess}),
    };
    KeyListOption third{
        this,
        "ThirdCandidate",
        _("Select third candidate"),
        {},
        KeyListConstrain({KeyConstrainFlag::AllowModifierLess}),
    };
    KeyListOption forget{
        this,
        "ForgetWord",
        _("Forget word"),
        {Key("Control+7")},
        KeyListConstrain(),
    };
    KeyListOption togglePunctuation{
        this,
        "TogglePunctuation",
        _("Toggle Chinese punctuation"),
        {Key("Control+period")},
        KeyListConstrain(),
    };
    KeyListOption toggleWidth{
        this,
        "ToggleWidth",
        _("Toggle character width"),
        {Key("Shift+space")},
        KeyListConstrain(),
    };
)
// clang-format on
} // namespace fcitx
