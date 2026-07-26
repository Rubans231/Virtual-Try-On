"use client";

import { useEffect, useRef, useState } from "react";
import Image from "next/image";
import { Sparkles, Send, Loader2 } from "lucide-react";
import { Garment } from "@/types";

interface OutfitSlots {
    top: Garment | null;
    bottom: Garment | null;
    shoes: Garment | null;
    accessories: Garment[];
    confidence: number;
}

interface ChatTurn {
    role: "user" | "assistant";
    content: string;
    outfit?: OutfitSlots;
}

const SESSION_STORAGE_KEY = "vton_stylist_session_id";

export default function StylistChat({ onSelectGarment }: { onSelectGarment: (id: string) => void }) {
    const [sessionId, setSessionId] = useState<string | null>(null);
    const [turns, setTurns] = useState<ChatTurn[]>([]);
    const [input, setInput] = useState("");
    const [loading, setLoading] = useState(false);
    const scrollRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
        // Persist the session across reloads so outfit history/conversational
        // context (see backend: app.core.stylist.history) carries over.
        const existing = window.localStorage.getItem(SESSION_STORAGE_KEY);
        if (existing) setSessionId(existing);
    }, []);

    useEffect(() => {
        scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
    }, [turns]);

    const sendMessage = async () => {
        const message = input.trim();
        if (!message || loading) return;

        setTurns((prev) => [...prev, { role: "user", content: message }]);
        setInput("");
        setLoading(true);

        try {
            const res = await fetch("http://localhost:8000/api/v1/stylist/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message, session_id: sessionId }),
            });
            const data = await res.json();

            if (data.session_id && data.session_id !== sessionId) {
                setSessionId(data.session_id);
                window.localStorage.setItem(SESSION_STORAGE_KEY, data.session_id);
            }

            setTurns((prev) => [...prev, { role: "assistant", content: data.reply, outfit: data.outfit }]);
        } catch (err) {
            console.error("Stylist chat failed", err);
            setTurns((prev) => [
                ...prev,
                { role: "assistant", content: "Something went wrong reaching the stylist — try again?" },
            ]);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="flex flex-col h-full">
            <div ref={scrollRef} className="flex-1 overflow-y-auto pr-2 space-y-4 custom-scrollbar">
                {turns.length === 0 && (
                    <div className="text-sm text-neutral-500 bg-neutral-900/50 border border-neutral-800 rounded-xl p-4">
                        <Sparkles className="w-4 h-4 text-purple-400 mb-2" />
                        Tell me what you&apos;re dressing for — &quot;I have a job interview tomorrow&quot;,
                        &quot;something casual&quot;, &quot;an outfit for Tokyo in winter&quot; — and I&apos;ll pull
                        a complete look from your closet.
                    </div>
                )}

                {turns.map((turn, i) => (
                    <div key={i} className={turn.role === "user" ? "flex justify-end" : "flex justify-start"}>
                        <div
                            className={
                                turn.role === "user"
                                    ? "bg-purple-600 text-white rounded-2xl rounded-br-sm px-4 py-2 max-w-[85%] text-sm"
                                    : "bg-neutral-900 border border-neutral-800 rounded-2xl rounded-bl-sm px-4 py-3 max-w-[90%] text-sm space-y-3"
                            }
                        >
                            <p>{turn.content}</p>

                            {turn.outfit && (
                                <OutfitCard outfit={turn.outfit} onSelectGarment={onSelectGarment} />
                            )}
                        </div>
                    </div>
                ))}

                {loading && (
                    <div className="flex items-center space-x-2 text-neutral-500 text-sm">
                        <Loader2 className="w-4 h-4 animate-spin" />
                        <span>Thinking through your closet...</span>
                    </div>
                )}
            </div>

            <div className="flex items-center space-x-2 mt-3 pt-3 border-t border-neutral-800">
                <input
                    type="text"
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && sendMessage()}
                    placeholder="Ask for an outfit..."
                    className="flex-1 bg-neutral-900 border border-neutral-700 rounded-xl px-4 py-2.5 text-sm text-white focus:outline-none focus:border-purple-500 transition-colors"
                />
                <button
                    onClick={sendMessage}
                    disabled={loading || !input.trim()}
                    className="bg-purple-600 hover:bg-purple-500 disabled:opacity-40 disabled:cursor-not-allowed rounded-xl p-2.5 transition-colors"
                >
                    <Send className="w-4 h-4 text-white" />
                </button>
            </div>
        </div>
    );
}

function OutfitCard({ outfit, onSelectGarment }: { outfit: OutfitSlots; onSelectGarment: (id: string) => void }) {
    const slots: { label: string; garment: Garment | null }[] = [
        { label: "Top", garment: outfit.top },
        { label: "Bottom", garment: outfit.bottom },
        { label: "Shoes", garment: outfit.shoes },
    ];

    return (
        <div className="space-y-2">
            <div className="flex items-center justify-between">
                <span className="text-xs uppercase tracking-wide text-neutral-500">Recommended outfit</span>
                <span className="text-xs bg-purple-950 text-purple-300 px-2 py-0.5 rounded-full">
                    {Math.round(outfit.confidence * 100)}% match
                </span>
            </div>

            <div className="grid grid-cols-4 gap-2">
                {slots.map(
                    (slot) =>
                        slot.garment && (
                            <SlotThumbnail
                                key={slot.label}
                                label={slot.label}
                                garment={slot.garment}
                                onClick={() => onSelectGarment(slot.garment!.id)}
                            />
                        )
                )}
                {outfit.accessories.map((acc) => (
                    <SlotThumbnail key={acc.id} label="Accessory" garment={acc} onClick={() => onSelectGarment(acc.id)} />
                ))}
            </div>
        </div>
    );
}

function SlotThumbnail({ label, garment, onClick }: { label: string; garment: Garment; onClick: () => void }) {
    return (
        <button onClick={onClick} className="group text-left" title={`Use this ${label.toLowerCase()} for try-on`}>
            <div className="relative aspect-[3/4] rounded-lg overflow-hidden border border-neutral-700 group-hover:border-purple-500 transition-colors bg-neutral-800">
                <Image
                    src={`http://localhost:8000/${garment.image}`}
                    alt={label}
                    fill
                    sizes="120px"
                    className="object-cover"
                />
            </div>
            <span className="text-[10px] text-neutral-500 group-hover:text-purple-400">{label}</span>
        </button>
    );
}
