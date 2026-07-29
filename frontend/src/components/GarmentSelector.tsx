"use client";

import { Garment } from "@/types";
import { Check } from "lucide-react";
import Image from "next/image";

interface Props {
    garments: Garment[];
    selectedId: string | null;
    onSelect: (id: string) => void;
}

export default function GarmentSelector({ garments, selectedId, onSelect }: Props) {
    return (
        <div className="grid grid-cols-2 md:grid-cols-3 gap-4 auto-rows-fr">
            {garments.map((g) => (
                <div
                    key={g.id}
                    onClick={() => onSelect(g.id)}
                    className={`relative aspect-[3/4] rounded-xl overflow-hidden cursor-pointer border-2 transition-all ${selectedId === g.id ? "border-purple-500 shadow-lg shadow-purple-500/20" : "border-transparent hover:border-neutral-700"
                        }`}
                >
                    <Image
                        src={`http://localhost:8000/${g.image}`}
                        alt="Garment"
                        fill
                        sizes="(max-width: 768px) 50vw, 33vw"
                        className="object-cover bg-neutral-800"
                    />

                    {selectedId === g.id && (
                        <div className="absolute top-2 right-2 bg-purple-500 text-white p-1 rounded-full">
                            <Check className="w-4 h-4" />
                        </div>
                    )}

                    <div className="absolute bottom-0 inset-x-0 bg-gradient-to-t from-black/80 to-transparent p-3 pt-8">
                        <p className="text-xs text-white capitalize font-medium">
                            {g.metadata?.category || "Unknown"}
                        </p>
                    </div>
                </div>
            ))}
        </div>
    );
}
