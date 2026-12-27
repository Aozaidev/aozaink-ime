package com.rustime

import android.app.Activity
import android.content.Context
import android.content.res.Configuration
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.ViewGroup
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.content.ContextCompat

class CommonPhraseEditActivity : Activity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val key = intent.getStringExtra(EXTRA_PHRASE_KEY).orEmpty()
        val field = ClipboardStore.COMMON_PHRASES.firstOrNull { it.first == key }
        if (field == null) {
            finish()
            return
        }
        val label = field.second
        val themeMode = intent.getIntExtra(EXTRA_THEME_MODE, 0)
        val isNight = when (themeMode) {
            1 -> true
            2 -> false
            else -> (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
                Configuration.UI_MODE_NIGHT_YES
        }
        val cfg = Configuration(resources.configuration).apply {
            uiMode = (uiMode and Configuration.UI_MODE_NIGHT_MASK.inv()) or
                if (isNight) Configuration.UI_MODE_NIGHT_YES else Configuration.UI_MODE_NIGHT_NO
        }
        val colorCtx: Context = createConfigurationContext(cfg)
        fun color(resId: Int) = ContextCompat.getColor(colorCtx, resId)
        val density = resources.displayMetrics.density
        fun dp(v: Int) = (v * density).toInt()

        window?.apply {
            setBackgroundDrawable(ColorDrawable(Color.TRANSPARENT))
            addFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND)
            attributes = attributes.apply { dimAmount = 0.35f }
            setSoftInputMode(
                WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE or
                    WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE,
            )
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(18), dp(20), dp(18))
            background = hostRounded(
                color(R.color.kb_bg),
                dp(14).toFloat(),
                color(R.color.app_card_stroke),
                dp(1),
            )
        }

        val title = TextView(this).apply {
            text = label
            setTextColor(color(R.color.text_primary))
            textSize = 17f
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        }
        root.addView(title)

        val store = ClipboardStore(this)
        val edit = EditText(this).apply {
            setText(store.getPhrase(key))
            hint = label
            setHintTextColor(color(R.color.text_muted))
            setTextColor(color(R.color.text_primary))
            textSize = 15f
            background = hostRounded(
                color(R.color.key_face),
                dp(7).toFloat(),
                color(R.color.kb_hairline),
                dp(1),
            )
            setPadding(dp(12), dp(9), dp(12), dp(9))
            if (key == "phone") {
                inputType = InputType.TYPE_CLASS_PHONE
                setSingleLine(true)
            } else if (key == "email") {
                inputType = InputType.TYPE_CLASS_TEXT
                setSingleLine(true)
            } else {
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
                maxLines = 4
            }
            imeOptions = EditorInfo.IME_ACTION_DONE
        }
        root.addView(edit, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply { topMargin = dp(14) })

        val btnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.END or Gravity.CENTER_VERTICAL
        }
        val btnCancel = TextView(this).apply {
            text = "取消"
            gravity = Gravity.CENTER
            textSize = 13.5f
            setTextColor(color(R.color.text_secondary))
            setPadding(dp(16), 0, dp(16), 0)
            background = hostRounded(color(R.color.key_action_face), dp(6).toFloat())
            isClickable = true
            setOnClickListener { finish() }
        }
        val btnSave = TextView(this).apply {
            text = "保存"
            gravity = Gravity.CENTER
            textSize = 13.5f
            setTextColor(color(R.color.app_accent_on))
            setPadding(dp(18), 0, dp(18), 0)
            background = hostRounded(color(R.color.app_accent), dp(6).toFloat())
            isClickable = true
            setOnClickListener {
                store.savePhrase(key, edit.text.toString())
                finish()
            }
        }
        btnRow.addView(btnCancel, LinearLayout.LayoutParams(dp(76), dp(36)))
        btnRow.addView(btnSave, LinearLayout.LayoutParams(dp(84), dp(36)).apply { marginStart = dp(10) })
        root.addView(btnRow, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply { topMargin = dp(16) })

        setContentView(root)
        val maxWidthPx = (resources.displayMetrics.widthPixels - dp(44)).coerceAtMost(dp(380))
        window?.setLayout(maxWidthPx, ViewGroup.LayoutParams.WRAP_CONTENT)

        edit.requestFocus()
        edit.setSelection(edit.text.length)
        edit.postDelayed({
            if (!isFinishing) {
                val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
                imm.showSoftInput(edit, 0)
            }
        }, 120L)
    }

    override fun onResume() {
        super.onResume()
        val maxWidthPx = (resources.displayMetrics.widthPixels - 44 * resources.displayMetrics.density)
            .toInt()
            .coerceAtMost((380 * resources.displayMetrics.density).toInt())
        window?.setLayout(maxWidthPx, ViewGroup.LayoutParams.WRAP_CONTENT)
    }

    companion object {
        const val EXTRA_PHRASE_KEY = "extra_phrase_key"
        const val EXTRA_THEME_MODE = "extra_theme_mode"
    }
}
